"""Image-only AIRS inference with frozen category and static calibration."""

import argparse, json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--images",
        "--input",
        dest="images",
        required=True,
        help="One image or a flat image directory",
    )
    p.add_argument("--sam3-checkpoint", required=True, help="Official SAM3 sam3.pt")
    p.add_argument("--airs-checkpoint")
    p.add_argument("--category-checkpoint")
    p.add_argument(
        "--candidate-cache-only",
        action="store_true",
        help="Export Train candidate queries/statistics for separate supervision, without a category head",
    )
    p.add_argument("--config", default="configs/airs_sam3.yaml")
    p.add_argument("--output", required=True)
    p.add_argument(
        "--visualize",
        action="store_true",
        help="Save overlays of the actual panoptic output",
    )
    p.add_argument(
        "--save-calibration-inputs",
        action="store_true",
        help="Save pre-calibration PNGs and component features for Train-only fitting",
    )
    p.add_argument(
        "--static-calibrator",
        help="For local checkpoints, use AIRS.pth or a fitted calibration JSON",
    )
    p.add_argument(
        "--weights",
        type=Path,
        help="Released AIRS.pth",
    )
    p.add_argument(
        "--seed",
        type=int,
        choices=[0, 1, 2],
        default=0,
        help="Seed of the AIRS checkpoint",
    )
    p.add_argument(
        "--semantic-only",
        action="store_true",
        help="Run only the obstacle/water/sky branch",
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    need_head = not (a.candidate_cache_only or a.semantic_only)
    if a.weights:
        if (
            any(
                (
                    a.airs_checkpoint,
                    a.category_checkpoint,
                    a.static_calibrator,
                )
            )
            or a.seed != 0
            or a.config != "configs/airs_sam3.yaml"
        ):
            p.error("Use the released seed-0 weights without overrides")
    elif (
        not a.airs_checkpoint
        or (need_head and not a.static_calibrator and not a.save_calibration_inputs)
        or (need_head and not a.category_checkpoint)
    ):
        p.error(
            "Provide --weights AIRS.pth or local --airs-checkpoint with --category-checkpoint and --static-calibrator for panoptic inference"
        )
    if (
        not need_head
        and a.save_calibration_inputs
        or a.semantic_only
        and a.candidate_cache_only
    ):
        p.error("Incompatible inference modes")
    import sys

    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "vendor/sam3")]
    import numpy as np
    import torch, yaml
    from airs_sam3.weights import assemble, digest, OFFICIAL

    if digest(a.sam3_checkpoint) != OFFICIAL:
        raise ValueError("Unexpected SAM3 base checkpoint")
    if a.weights:
        a.config = root / "configs/airs_sam3.yaml"
    from PIL import Image
    from sam3.model_builder import build_airs_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from airs_sam3.category import Head, choose, visual_fuse
    from airs_sam3.candidate_features import extract, encode
    from airs_sam3.calibration.component import refine
    from airs_sam3.instance_io import final_instances, save_overlay

    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    cfg = yaml.safe_load(Path(a.config).read_text())["trainer"]["model"]["airs_cfg"]
    model = build_airs_sam3_image_model(
        bpe_path=str(root / "vendor/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        device="cpu",
        eval_mode=True,
        checkpoint_path=a.sam3_checkpoint,
        load_from_HF=False,
        compile=False,
        freeze_sam3=True,
        train_mask_decoder=False,
        airs_return_debug=False,
        airs_cfg=cfg,
    )
    ck, calibrator = assemble(model, a, need_head)
    model.eval().requires_grad_(False).to(a.device)
    if need_head:
        head = Head()
        head.load_state_dict(ck["state_dict"])
        head.eval().requires_grad_(False)
    processor = Sam3Processor(
        model,
        device=a.device,
        confidence_threshold=float(np.nextafter(np.float32(0.5), np.float32(0))),
    )
    captured = {}
    original = model.forward_grounding

    def capture(*args, **kwargs):
        out = original(*args, **kwargs)
        score = (
            out["pred_logits"].sigmoid()
            * out["presence_logit_dec"].sigmoid().unsqueeze(1)
        ).squeeze(-1)
        keep = score > 0
        captured["scores"] = score[keep].detach().cpu().numpy().copy()
        captured["queries"] = out["queries"][keep].detach().float().cpu().numpy().copy()
        return out

    if not a.semantic_only:
        model.forward_grounding = capture
    prompts = {
        11: "boat or ship",
        12: "row boat",
        13: "paddle board",
        14: "buoy",
        15: "swimmer",
        16: "animal",
        17: "floating object",
        19: "other obstacle",
    }
    colors = np.asarray([[247, 195, 37], [41, 167, 224], [90, 75, 164]], np.uint8)
    dest = Path(a.output)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(
            "Choose a new or empty output directory to prevent mixing predictions"
        )
    dest.mkdir(parents=True, exist_ok=True)
    for folder in (
        ["panoptic", "semantic_rgb"]
        if need_head and calibrator is not None
        else ["semantic_rgb"]
        if a.semantic_only
        else []
    ):
        (dest / folder).mkdir(parents=True, exist_ok=True)
    source = Path(a.images)
    images = (
        [source]
        if source.is_file()
        else sorted(
            p
            for p in source.iterdir()
            if p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg"]
        )
    )
    if not images:
        raise ValueError("No input images")
    if len({p.stem for p in images}) != len(images):
        raise ValueError("Duplicate image stems")
    manifest = {"format": "airs_instances_v1", "images": [], "annotations": []}
    with torch.inference_mode():
        for image_id, path in enumerate(images, start=1):
            if image_id == 1 or image_id % 10 == 0 or image_id == len(images):
                print(f"[{image_id}/{len(images)}] {path.name}", flush=True)
            im = Image.open(path).convert("RGB")
            ev = np.zeros((3, im.height, im.width), np.float32)
            state = processor.set_image(im)
            for c, prompt in enumerate(["obstacle", "water", "sky"]):
                result = processor.set_text_prompt(prompt=prompt, state=state)
                for k, s in enumerate(result["scores"].cpu().tolist()):
                    ev[c] = np.maximum(
                        ev[c], result["mask_probabilities"][k, 0].cpu().numpy() * s
                    )
                for key in [
                    "mask_logits",
                    "mask_probabilities",
                    "masks",
                    "boxes",
                    "scores",
                ]:
                    state.pop(key, None)
            hard = ev.copy()
            hard[0] = np.maximum(hard[0], 0.5)
            semantic = hard.argmax(0).astype(np.uint8)
            if a.semantic_only:
                Image.fromarray(colors[semantic]).save(
                    dest / "semantic_rgb" / f"{path.stem}.png"
                )
                continue
            candidates = []
            visual = {}
            state = processor.set_image(im)
            for cat, prompt in prompts.items():
                result = processor.set_text_prompt(prompt=prompt, state=state)
                scores = result["scores"].cpu().tolist()
                indices = np.flatnonzero(captured["scores"] >= 0.5)
                if not np.array_equal(
                    np.asarray(scores, np.float32), captured["scores"][indices]
                ):
                    raise ValueError("Query ordering mismatch")
                for k, s in enumerate(scores):
                    native = int(indices[k])
                    identity = f"{path.stem}:{cat}:{native}"
                    candidates.append(
                        {
                            "category_id": cat,
                            "native_candidate_index": native,
                            "candidate_identity": identity,
                            "score": float(s),
                            "passed_confidence": True,
                            "segmentation": encode(
                                (result["mask_probabilities"][k, 0] >= 0.5)
                                .cpu()
                                .numpy()
                            ),
                        }
                    )
                    visual[identity] = captured["queries"][native].copy()
                for key in [
                    "mask_logits",
                    "mask_probabilities",
                    "masks",
                    "boxes",
                    "scores",
                ]:
                    state.pop(key, None)
            selected, x, groups = extract(candidates, semantic)
            z = (
                np.stack([visual[c["candidate_identity"]] for c in selected])
                if selected
                else np.zeros((0, 256), np.float32)
            )
            if a.candidate_cache_only:
                import gzip

                for c in selected:
                    if isinstance(c["segmentation"]["counts"], bytes):
                        c["segmentation"]["counts"] = c["segmentation"][
                            "counts"
                        ].decode("ascii")
                np.savez_compressed(dest / f"{path.stem}.npz", Z=z, X=x)
                with gzip.open(
                    dest / f"{path.stem}.json.gz", "wt", encoding="utf-8"
                ) as f:
                    json.dump(selected, f)
                continue
            prob = (
                head(
                    torch.tensor(z, dtype=torch.float32),
                    torch.tensor((x - ck["mean"]) / ck["std"], dtype=torch.float32),
                )
                .softmax(1)
                .numpy()
            )
            chosen, _ = choose(selected, groups, prob)
            pan, records = visual_fuse(chosen, semantic)
            if a.save_calibration_inputs:
                from airs_sam3.calibration.features import features

                _, x_static, area = features(pan, ev[:, pan[:, :, 0] == 1])
                directory = dest / "calibration_inputs"
                directory.mkdir(exist_ok=True)
                Image.fromarray(pan).save(directory / f"{path.stem}.png")
                np.savez_compressed(
                    directory / f"{path.stem}.npz", X=x_static, area=area
                )
                if calibrator is None:
                    continue
            calibrated = refine(pan, ev, calibrator)
            Image.fromarray(calibrated).save(dest / "panoptic" / f"{path.stem}.png")
            Image.fromarray(colors[semantic]).save(
                dest / "semantic_rgb" / f"{path.stem}.png"
            )
            manifest["images"].append(
                {
                    "id": image_id,
                    "file_name": path.name,
                    "width": im.width,
                    "height": im.height,
                }
            )
            manifest["annotations"].extend(
                final_instances(calibrated, records, image_id)
            )
            if a.visualize:
                (dest / "visualizations").mkdir(exist_ok=True)
                save_overlay(
                    im, calibrated, dest / "visualizations" / f"{path.stem}.png"
                )
    (dest / "images.txt").write_text(
        "".join(path.stem + "\n" for path in images), encoding="utf-8"
    )
    if need_head and calibrator is not None:
        (dest / "instances.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
    main()
