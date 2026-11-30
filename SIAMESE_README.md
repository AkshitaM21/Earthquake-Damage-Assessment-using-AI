# Siamese earthquake assessment experiments

`siamese_model.py` shares a five-scale encoder across the pre-event and post-event images. At each scale it projects the concatenated post-event features and absolute feature differences before decoding. `run_siamese.py` compares post-only, early fusion and Siamese using identical split membership, update budgets and task losses. The original trainer and baseline checkpoint format are unchanged.

## Reproduce the small CPU runs

Use a Python environment with PyTorch, NumPy, SciPy, Pillow and Shapely installed. The run writes a checkpoint per arm and a machine-readable report. Use a fresh output directory for each run.

```powershell
python run_siamese.py --task building --synthetic --epochs 8 --out outputs/siamese_building
python run_siamese.py --task corridor --synthetic --epochs 8 --review-budget 6 --out outputs/siamese_corridor
```

The procedural fixtures have 32 training and 16 validation examples per task, drawn with separate seeds. These runs test training and metric code under simple, known conditions. Their scores measure fixture behavior and cannot establish accuracy on satellite imagery. The building fixture uses separated rectangular objects with component matching at IoU 0.50. The ground fixture uses simulated visible changes and coverage loss.

The recorded CPU outputs are [building results](reports/siamese_building_fixture.json) and [corridor results](reports/siamese_corridor_fixture.json).

## Springer manuscripts and results provenance

| Manuscript | Results derived from this repository |
| --- | --- |
| Building Damage Assessment | Table 3 and Fig. 4 use [the building experiment report](reports/siamese_building_fixture.json). |
| Ground Disturbance Near Roads and Utilities | Table 4 and Fig. 4 use [the corridor experiment report](reports/siamese_corridor_fixture.json). The separately cited Palu observations are external case-study evidence. |

## Use prepared imagery

- **Building.** Pass `--xbd-index data/indexes/xbd_256_v1` instead of `--synthetic`. This uses the existing paired patch loader and reconstructed-parent development pixel evaluator. The real xBD route does not run the synthetic component proxy or load the earthquake test partition.
- **Corridor.** Pass `--corridor-dir data/corridor` instead of `--synthetic`. Supply two NumPy archives, `train.npz` and `validation.npz`, with a consistent grid inside each archive. Prepare them from aligned, reviewed imagery and independently adjudicated corridor geometry. Include only verified positives and negatives in the reference used for scoring. Assign whole events or disjoint spatial blocks to separate splits before extracting windows.

| Corridor archive field | Shape and meaning |
| --- | --- |
| `image` | `N×6×H×W` uint8 pre-event RGB then post-event RGB |
| `indicators` | `N×3×H×W` binary scar/deposit, spreading/flow, and possible ejecta masks |
| `observable` | `N×H×W` binary reviewed visibility mask |
| `segment_mask` | `N×H×W` binary buffer for the segment represented by this window |
| `positive` | `N` binary independently verified segment status |
| `group`, `segment_id` | `N` nonempty Unicode strings. Groups and segment IDs must be disjoint across splits |

Corridor scoring excludes windows below 50% predicted coverage from the review list, ranks the remaining segments by the highest class-mean score in their observed buffer, and breaks ties by segment ID. The recall denominator includes all verified positives in the input set, including abstentions. A review budget counts segments rather than kilometers.
