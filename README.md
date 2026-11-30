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

## Repository layout

| Path | Purpose |
| --- | --- |
| `run_siamese.py` | Training and evaluation for building damage and corridor screening |
| `siamese_model.py`, `xbdmodel.py` | Shared-weight Siamese network and comparison models |
| `xbddata.py`, `xbdtrain.py`, `xbdprep/` | xBD loading, parent-image reconstruction and evaluation |
| `build_patch_index.py` | Build a patch index from a verified, processed xBD dataset |
| `reports/` | Recorded Siamese experiment settings and metrics |
| `tests/` | Model, training and patch-loader contract checks |

## Use prepared data

- **Building damage:** Obtain xBD through its official distribution. Use a reviewed and processed xBD dataset with train and development splits. Run `python build_patch_index.py --processed data/processed/xbd_v1 --out data/indexes/xbd_256_v1` to index it. Pass `--xbd-index data/indexes/xbd_256_v1` in place of `--synthetic` to train on those tiles and score reconstructed development images.
- **Corridor screening:** Prepare aligned image pairs, visibility labels and independently verified corridor outcomes in the [documented archive format](SIAMESE_README.md#use-prepared-imagery). Pass `--corridor-dir data/corridor` in place of `--synthetic`.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```
