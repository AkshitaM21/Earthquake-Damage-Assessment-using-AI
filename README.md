# Earthquake Damage Assessment Using AI

This research project uses paired satellite imagery to study two post-earthquake assessment tasks: assigning visible building damage categories and screening roads and utility corridors for signs of ground disturbance. A shared-weight Siamese encoder compares the two dates at multiple scales. The experiment runner compares it with post-event-only and early-fusion U-Nets under the same training budget.

## Reproduce the Siamese experiments

From the repository root, install the tested CPU environment and run the two small experiments:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-siamese.txt
.\.venv\Scripts\python.exe run_siamese.py --task building --synthetic --epochs 8 --out outputs/siamese_building
.\.venv\Scripts\python.exe run_siamese.py --task corridor --synthetic --epochs 8 --review-budget 6 --out outputs/siamese_corridor
```

The recorded runs use Python 3.13 and PyTorch 2.15.0 on CPU. Each arm trained on 32 synthetic examples for eight epochs and evaluated 16 separate examples. Each run writes model weights plus a JSON report.

| Model | Building footprints with correct severity, out of 16 | Affected corridors retrieved, budget of 6 |
| --- | ---: | ---: |
| Post-event only | 0 | 5 |
| Early fusion | 4 | 3 |
| Siamese | 0 | 5 |

The [building report](reports/siamese_building_fixture.json) and [corridor report](reports/siamese_corridor_fixture.json) contain the full metrics and training losses. These results describe controlled synthetic examples. Real-earthquake validation is the next research milestone. See the [Siamese guide](SIAMESE_README.md) for prepared xBD inputs, the corridor archive format and the mapping between reports and manuscript results.

## Earlier development experiments

The sections below document the existing xBD U-Net and YOLO experiments. Their checkpoints, settings and development-validation results are preserved for reproducibility.

## Repository layout

```text
configs/       Model configurations
models/        Eight trained best/last checkpoints, configs and SHA-256 manifest
reports/       Run settings, epoch results and aggregate fusion metrics
manuscripts/   Latest reviewed research manuscript
xbdprep/       Preprocessing package
tests/         Model, data, training and fusion contract tests
docs/          Historical workspace guide
*.py           Runnable pipeline entry points (run from repository root)
```

Entry-point scripts remain at the root to preserve their imports and relative paths. The large `data/`, local `outputs/`, Python environments, downloaded base weights and caches are intentionally excluded. Original experiment outputs remain on the development machine.

## Trained models

| Directory | Training | Contents |
|---|---|---|
| `models/unet_post/` | One epoch, post-event RGB | best.pt, last.pt, config.json |
| `models/unet_paired/` | One epoch, pre/post RGB | best.pt, last.pt, config.json |
| `models/yolo_pilot/` | Three epochs, 1,000 images | best.pt, last.pt |
| `models/yolo_extended/` | Twenty epochs, 1,000 images | best.pt, last.pt |

All checkpoints are committed as actual Git files, not download placeholders or LFS pointers. Each is below 24 MB. Verify after cloning:

```powershell
python verify_models.py
```

U-Net checkpoints include optimizer, scaler and epoch state. The original trainer checks exact source/data/environment provenance before resuming. YOLO final checkpoints are stripped by Ultralytics: they support inference and new fine-tuning runs, but do not provide exact optimizer-state resumption.

## Environment

Original model runs used Python 3.12.6, PyTorch 2.5.1+cu121, an RTX 2050 with 4 GB VRAM, and Ultralytics 8.4.177 for YOLO. Install the appropriate PyTorch build for your machine, then install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-preprocess.txt
pip install ultralytics==8.4.177
```

This is not a full independent dependency lock. The recorded run configs in `reports/` document the original environment and settings. Word-based manuscript rendering is Windows-specific.

## Use a trained YOLO model

```python
from ultralytics import YOLO
model = YOLO('models/yolo_extended/best.pt')
model.predict(source='path/to/post_event_image.png', imgsz=640, conf=0.25, save=True)
# Start a NEW fine-tuning experiment after preparing your dataset:
# model.train(data='path/to/data.yaml', epochs=20, imgsz=640,
#             batch=2, device=0, workers=0, project='outputs', name='new_experiment')
```

## Load the paired U-Net

```python
import json
import torch
from xbdmodel import build_model
config = json.load(open('models/unet_paired/config.json'))
model = build_model(config)
checkpoint = torch.load('models/unet_paired/best.pt', map_location='cpu', weights_only=True)
model.load_state_dict(checkpoint['model'])
model.eval()
```

Inputs are float32 tensors, pre-event RGB followed by post-event RGB, scaled by 255; the post-only model uses three channels. See [MODEL_README.md](MODEL_README.md) for masks, decoding and metric definitions. Only load checkpoints you trust.

## Data and continuation

Obtain xBD imagery through its official distribution and applicable terms. Raw satellite imagery is not redistributed here. The original extraction/preprocessing scripts require the six-part archive and local data paths; do not run them before reading [TRAINING_README.md](TRAINING_README.md), [YOLO_README.md](YOLO_README.md) and [EXTENDED_EXPERIMENT_README.md](EXTENDED_EXPERIMENT_README.md).

Historical scripts point to `outputs/...` checkpoints. To reconstruct those artifact paths from the published copies, run `python restore_artifacts.py`. It refuses to overwrite different existing files. It does not restore datasets, absolute-path manifests or a fully reproducible training environment. For new experiments, adapt data roots/configurations and use fresh output directories. Do not bypass provenance checks to claim an exact resume.

## Measured results

| Experiment / evaluator | mAP50 | mAP50-95 |
|---|---:|---:|
| YOLO 3 epochs, standalone validation | 0.0884 | 0.0361 |
| YOLO 20 epochs, standalone validation | 0.1619 | 0.0685 |
| YOLO 20 epochs, shared fusion evaluator | 0.1615 | 0.0680 |
| YOLO + U-Net, shared fusion evaluator | 0.0125 | 0.0058 |

Detection results use 100 development validation images. U-Net severity pixel macro F1 was 0.0738 (post-only) and 0.0731 (paired), with zero recall for the damaged classes. Pixel F1 and bounding-box mAP are not interchangeable. Validation was used for checkpoint selection, not independent testing. See `reports/` for exact measured values and `manuscripts/` for the paper.

## Documentation

- [Siamese building damage and corridor experiments](SIAMESE_README.md)

- [Preprocessing and historical commands](docs/WORKSPACE_HISTORY.md) — original local workflow; links to excluded outputs require local artifacts.
- [Model architecture](MODEL_README.md)
- [Training runner](TRAINING_README.md)
- [YOLO experiments](YOLO_README.md)
- [Fusion and longer training](EXTENDED_EXPERIMENT_README.md)
- [Inference demonstration](DATAFLOW_README.md)

Upstream software, pretrained models and datasets have their own licensing terms. No blanket license for third-party materials or satellite imagery is implied by this repository.
