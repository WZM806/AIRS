# AIRS: Instance-Aware Feature Restoration for Robust Maritime Segmentation

AIRS restores multi-scale SAM3 features through feature decoupling, region graph reasoning and prototype memory. Fixed text queries produce instance, semantic and panoptic segmentation from a single maritime image.

![Panoptic predictions on three LaRS validation scenes](docs/panoptic.svg)

*LaRS validation predictions from the epoch-21 checkpoint (seed 0). Colors distinguish individual obstacles within each scene.*

## Weights

| Model | Source | Local path |
|---|---|---|
| Frozen SAM3 | [Meta · request access](https://huggingface.co/facebook/sam3) | `checkpoints/sam3.pt` |
| AIRS (epoch 21, seed 0) | [Download AIRS.pth](https://github.com/WZM806/AIRS/releases/download/v1.0.0/AIRS.pth) | `checkpoints/AIRS.pth` |

Download the original `sam3.pt` separately from Meta. `AIRS.pth` contains the AIRS module, the category head with its normalization statistics, and the static component calibrator. It contains no SAM3 weights.

## Quick start

Use Linux, Python 3.10 and a CUDA GPU. Place both checkpoints in the paths above and run from the repository root.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python scripts/infer_lars.py --sam3-checkpoint checkpoints/sam3.pt --weights checkpoints/AIRS.pth \
  --input /path/to/image.jpg --output outputs/demo --visualize
```

Open `outputs/demo/visualizations/` for overlays. The same run writes scored masks to `instances.json`, panoptic PNGs to `panoptic/` and three-class maps to `semantic_rgb/`. Input may also be a flat directory of images with unique stems. Use a fresh output directory for each run.

## Data and reproduction

| Dataset | Use in AIRS | Access |
|---|---|---|
| LaRS v1.0.0 | Training and validation | [Dataset](https://lojzezust.github.io/lars-dataset/) · [Terms](https://lojzezust.github.io/lars-dataset/terms.html) |
| MODS | Frozen transfer evaluation only | [Dataset and official evaluator](https://github.com/bborja/mods_evaluation#readme) |

Obtain both datasets from their providers. Images and annotations are excluded. See [training and evaluation](TRAINING.md) for the full workflow, [AIRS](vendor/sam3/sam3/model/airs.py) for the module and [configuration](configs/airs_sam3.yaml) for the 21-epoch recipe.

## Acknowledgments

We build on [SAM3](https://github.com/facebookresearch/sam3) and thank the LaRS and MODS teams. Please cite the original works for the resources you use. [References and licenses](THIRD_PARTY_NOTICES.md).
