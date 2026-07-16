# TRACE

This repository contains the inference implementation for TRACE, a training-free
open-vocabulary change-detection method built on a frozen SAM3 image backbone.

## Included Material

```text
TRACE/
  run_trace.py
  configs/                       # dataset/category configurations
  tools/validate_selector.py     # APS decision validator
  trace_ovcd/                    # TRACE implementation
  third_party/sam3/              # local official SAM3 checkout (not committed)
  pyproject.toml
  requirements.txt
```

The repository intentionally excludes datasets, model checkpoints, cached
features, generated masks, and experiment logs.

## Environment

- Python 3.10 or newer
- PyTorch with CUDA support
- A CUDA-capable GPU
- A local SAM3 image-model checkpoint

Install the Python dependencies and TRACE from the archive root:

```bash
git clone --depth 1 https://github.com/facebookresearch/sam3.git third_party/sam3
pip install -r requirements.txt
pip install -e .
```

TRACE expects the official SAM3 source under `third_party/sam3`. The SAM3
source and checkpoint are not redistributed in this repository. Follow the
official SAM3 instructions to obtain its image-model checkpoint, then place it
at `checkpoints/sam3.pt` or pass another local path through `--sam-ckpt`.

## Data Preparation

TRACE directly reads paired image directories and performs no additional
dataset-specific preprocessing. The public benchmark datasets are not
redistributed because of archive-size and redistribution constraints. Use the
official dataset releases and keep matching T1/T2 images under directories
such as:

```text
data/
  WHU-CD/test/A/                 # T1 images
  WHU-CD/test/B/                 # T2 images
  LEVIR-CD/test/A/
  LEVIR-CD/test/B/
  S2Looking/test/A/
  S2Looking/test/B/
  SECOND/test/A/
  SECOND/test/B/
```

Paired files must have identical filenames in the two epoch directories. The
example JSON files use these relative paths. If a dataset is stored elsewhere,
edit only `img_a`, `img_b`, `sam_ckpt`, and `out_dir` for the local machine.

## Run TRACE

Example using the WHU-CD configuration:

```bash
python run_trace.py --config configs/whu.json --auto-mode
```

Equivalent direct command:

```bash
python run_trace.py \
  --img-a data/WHU-CD/test/A \
  --img-b data/WHU-CD/test/B \
  --prompt building \
  --sam-ckpt checkpoints/sam3.pt \
  --auto-mode \
  --out-dir outputs/whu
```

For multiple local GPUs, add `--gpus 0,1,...`. GPU identifiers are deliberately
not stored in the released configurations.

For directory inputs, TRACE writes one binary PNG per input pair using the T1
filename. For a single image pair, it additionally writes intermediate sparse,
dense, response, and similarity maps for inspection.

## Automatic Prior Selector

APS can be checked without writing prediction masks:

```bash
python tools/validate_selector.py \
  --config configs/whu.json configs/levir.json \
           configs/s2looking.json configs/second_building.json \
  --sam-ckpt checkpoints/sam3.pt
```

APS deterministically samples ten approximately uniform pairs from the
filename-sorted target set. It uses prompt semantics and unlabeled frozen
backbone outputs only. Cached backbone states from the sampled pairs are reused
during formal prediction.

## Reproducibility Notes

- TRACE performs inference only; no training or fine-tuning is required.
- The configurations contain the prompts and operating parameters used for the
  corresponding reported runs.
- The shared TRACE post-processing thresholds are fixed across datasets and
  categories.
- Dataset paths, checkpoint paths, output paths, and GPU identifiers are local
  runtime settings and do not affect the method.
- The TRACE implementation is contained in this repository; SAM3 remains an
  external frozen-backbone dependency.

## Third-Party Notice

SAM3 is a third-party dependency and is governed by its own license. Neither
the SAM3 source nor its model checkpoint is redistributed here.
