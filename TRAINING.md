# AIRS training and evaluation

## Data

Obtain LaRS v1.0.0 and the [official SAM3 checkpoint](https://huggingface.co/facebook/sam3). Use Bash from the repository root. Set the paths below to local directories.

```bash
LARS=/path/to/LaRS
BASE=checkpoints/sam3.pt
AIRS=checkpoints/AIRS.pth
DATA=/path/to/prepared
OUT=/path/to/run
IMAGES="$LARS/lars_v1.0.0_images"
ANN="$LARS/lars_v1.0.0_annotations"
CSV="$DATA/lars/train_difficulty_distribution.csv"

python scripts/prepare_lars_coco.py --lars-root "$LARS" --output-dir "$DATA/lars"
python scripts/prepare_difficulty_curriculum.py --train-json "$DATA/lars/train.json" \
  --images "$IMAGES/train/images" --semantic-masks "$ANN/train/semantic_masks" --output "$CSV"
```

## Training

The AIRS stage freezes SAM3 and updates 2,973,956 parameters. It uses 1008 × 1008 inputs, BF16, AdamW and two single-image microbatches per update. The 2,034 eligible Train images yield 1,017 updates per epoch. The learning rate stays at 5e-5 through epoch 12 and follows the [original cosine schedule](airs_sam3/training.py) through epoch 21.

```bash
common=(--sam3-checkpoint "$BASE" --images "$IMAGES" --annotations "$ANN"
        --difficulty-csv "$CSV" --data "$DATA" --seed 0)
python scripts/train_airs.py "${common[@]}" --output "$OUT/airs"
```

Use a new output directory for each seed. To resume a trusted local run, repeat the command with `--resume`. For seeds 1 and 2, change `--seed` in both the training and inference commands and fit a separate category head for each run.

Fit a category head for this checkpoint. The fixed [Train partition](configs/calibration_split.json) uses 2,085 images for fitting and 520 for model selection. This split applies to the category head. The AIRS stage uses its own eligibility criteria within Train. Select the head with the highest macro-F1 on the 520 images.

```bash
model=(--sam3-checkpoint "$BASE" --airs-checkpoint "$OUT/airs/checkpoints/checkpoint_21.pt" --seed 0)
python scripts/infer_lars.py "${model[@]}" --input "$IMAGES/train/images" \
  --candidate-cache-only --output "$OUT/candidates"
python scripts/prepare_category_data.py --cache "$OUT/candidates" \
  --annotations "$ANN/train" --output "$OUT/arrays"
python scripts/train_category_head.py --train "$OUT/arrays/train.npz" \
  --calibration "$OUT/arrays/calibration.npz" --output "$OUT/category"
```

## Static calibration

The three runs share one static component calibrator fitted on LaRS Train predictions from seed 1. For local checkpoints, `--static-calibrator "$AIRS"` reads only the calibration parameters from the release for use in prediction.

To refit it, use the seed-1 model and its category head. Set `model` and `OUT` to that run as above. The fit uses the 2,085 training images and a fixed decision threshold of 0.8.

```bash
python scripts/infer_lars.py "${model[@]}" --category-checkpoint "$OUT/category/best.pt" \
  --input "$IMAGES/train/images" --save-calibration-inputs --output "$OUT/static"
python scripts/train_static_calibrator.py --inputs "$OUT/static/calibration_inputs" \
  --annotations "$ANN/train" --output "$OUT/static.json"
```

To use this fit across runs, pass the same JSON path to `--static-calibrator` for each local checkpoint.

## LaRS validation

Use all 198 validation images. The instance evaluator reports category-aware and class-agnostic mask metrics. The static calibrator affects panoptic output only. For the supplied weights, replace the first line below with `weights=(--sam3-checkpoint "$BASE" --weights "$AIRS")`.

```bash
weights=("${model[@]}" --category-checkpoint "$OUT/category/best.pt" --static-calibrator "$AIRS")
python scripts/infer_lars.py "${weights[@]}" --input "$IMAGES/val/images" --output "$OUT/val"
python scripts/eval_instances.py --lars-root "$LARS" --gt "$DATA/lars/val.json" \
  --predictions "$OUT/val/instances.json" --output "$OUT/instances.json"
python scripts/eval_semantic.py --lars-root "$LARS" \
  --predictions "$OUT/val/semantic_rgb" --output "$OUT/semantic.json"
```

For panoptic quality, use the [LaRS evaluator](https://github.com/lojzezust/lars_evaluator/tree/204edd41a04cb5d3f1be8b40fab37f7a7008f8ec) at the linked revision.

```bash
python scripts/eval_lars.py --evaluator /path/to/lars_evaluator --lars-root "$LARS" \
  --predictions "$OUT/val/panoptic" --output "$OUT/pq"
```

## MODS transfer

Obtain MODS from the [official project](https://github.com/bborja/mods_evaluation). Use its evaluator at revision `b243918cb142d76dee72141a562db94d6aa7649c`. Use the same checkpoint and thresholds on all left-camera sequences. Only semantic predictions are used.

```bash
python scripts/infer_lars.py --sam3-checkpoint "$BASE" --weights "$AIRS" --semantic-only \
  --input /path/to/sequence/left --output "$OUT/mods/sequence"
```

Repeat for each sequence. Place each `semantic_rgb/` directory's PNGs under `<SEGMENTATIONS>/AIRS-SAM3/<sequence>/`. In the official configuration set the dataset, calibration, segmentation and output paths, `SEGMENTATIONS.SEQ_FIRST: false` and `SEGMENTATIONS.INPUT_COLORS: [[247,195,37],[41,167,224],[90,75,164]]` for obstacle, water and sky respectively.

```bash
python scripts/eval_mods.py --evaluator /path/to/mods_evaluation --config /path/to/mods.yaml
```
