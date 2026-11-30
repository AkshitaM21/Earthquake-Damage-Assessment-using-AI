# Satellite damage inference demonstration

Open `outputs/dataflow_demo_v1/index.html` in a browser. This is a completed local demonstration using actual satellite imagery and the saved paired U-Net checkpoint. It is not a new training run or a claim of useful earthquake accuracy.

## What the code does

`demo_pipeline.py` selects two validation image pairs with a fixed random seed (2026), without inspecting labels or selecting attractive predictions. It verifies the frozen index, input image and mask hashes through the existing loader. Each 1024 x 1024 pair is divided into sixteen 256 x 256 patches. Pre RGB and post RGB are concatenated as six input channels, scaled by 255, and passed through the saved paired model in inference mode.

Five output channels (one localization logit and four severity logits) are stitched into the original pixel grid. Reconstruction rejects missing, overlapping or mixed-parent tiles. Predicted building probability at least 0.5 gates the severity argmax; ground-truth footprints do not gate predictions. Image-derived joint coverage marks invalid output pixels 255. Reference annotations are loaded for a separate review panel only.

Each example exports:

- `prediction_labels.png`: raw class IDs 0 background, 1 no damage, 2 minor, 3 major, 4 destroyed, 255 no coverage. This may appear almost black in an ordinary viewer.
- `prediction.tif`: the same integer predictions with available spatial tags copied from the original post-image and nodata 255. No reprojection or resampling occurs. Output pixels and copied tags are read back and compared exactly. This preserves source georeferencing, not an independent validation of positional accuracy.
- `prediction.npz`: labels, localization probability and joint coverage. Probabilities are not calibrated confidence estimates; use joint coverage when displaying them.
- Pre/post display images and separate prediction/reference overlays. Grey indicates excluded pixels; colored overlays are presentation images, not numeric targets.

`run.json` records selection, checkpoint/source/output hashes, device, processing durations, patch counts and predicted pixel counts. Counts are not building counts. Per-example durations exclude initial model loading and are not a controlled deployment benchmark.

## Observed results and limits

Both selected validation parents completed on CUDA, sixteen patches each. Their outputs contain background and no-damage predictions only, plus excluded pixels. This agrees with the unsuccessful pilot results. No accuracy improvement, earthquake generalization, YOLO detector, model ensemble, building-level severity aggregation or operational routing is demonstrated. No test imagery was opened and no checkpoint was changed.

The working path is now imagery → CNN features within U-Net → localization/severity predictions → stitched map → spatial export → visual review. The model remains unreliable. Do not describe this as a validated disaster-response product in the paper.

## Reproduce

From the project directory using the existing PyTorch/Pillow/NumPy/tifffile environment:

```powershell
python .\demo_pipeline.py --out outputs/dataflow_demo_v2
```

Use a new output directory; existing directories are refused. It defaults to CUDA when available, otherwise CPU. The code deliberately fixes selection to validation only. This is a bounded demonstration with no parameter updates, downloads or dependency installations. An interrupted run retains status `running`; only status `complete` confirms both examples and the gallery were produced.
