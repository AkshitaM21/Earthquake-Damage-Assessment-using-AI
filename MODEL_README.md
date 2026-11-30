# Model setup: compact building-damage baselines

This document records the initial model-setup stage. The subsequent training
runner and synthetic GPU checks are now complete; see [TRAINING_README.md](TRAINING_README.md)
for current readiness, measured GPU memory, and commands. Authorized one-epoch
dataset pilots have now been launched; see outputs/pilot_pair_v1/runs.json for
actual status. Statements below about CPU-only checks refer to model setup v1.

This stage implements two scratch-initialized networks and their loss/diagnostic
utilities. It does not implement a training runner or produce research accuracy.
Only synthetic CPU forward/backward correctness checks are run. There are no
optimizer steps, trained checkpoints, pretrained downloads, or real-image model
predictions. The existing frozen data and patch indexes remain unchanged.

## Files and responsibilities

| File | Purpose |
| --- | --- |
| `xbdmodel.py` | Architecture, model factory, masked objective, prediction decoding, pixel confusion counts |
| `configs/model_post_v1.json` | Post-image-only baseline configuration |
| `configs/model_paired_v1.json` | Paired pre/post early-fusion baseline configuration |
| `tests/test_model_setup.py` | Synthetic contracts and numerical correctness tests |
| `check_model_setup.py` | Runs tests plus both 256x256 CPU forward/backward checks and records versions/hashes |
| `outputs/model_setup_v1/checks.json` | Measured setup results; not an accuracy report |

Run from the project directory:

```powershell
python -m unittest discover -s tests -p test_model_setup.py -v
python check_model_setup.py --out outputs/model_setup_v2
```

Use a new report directory on reruns. The check refuses to overwrite an earlier
report. The scripts import the already installed PyTorch; no installation occurs.
The measured environment is Python 3.12.6 / PyTorch 2.5.1+cu121. This is the
existing environment, not a newly provisioned clean dependency lock.

The v1 report passed all ten model tests and both 256x256 synthetic CPU backward
checks. Post-only has 1,964,165 parameters and paired has 1,964,597. Finite gradients
were present for every parameter. Single synthetic CPU timings in the report are
diagnostics, not averaged hardware benchmarks or satellite inference latency.

## Architecture and fair comparison

Both baselines are compact U-Nets with encoder widths 16, 32, 64, 128, 256.
Each block contains two 3x3 convolutions, GroupNorm (four groups), and ReLU.
Four max-pooling stages reduce resolution. Each decoder interpolates to its skip
feature's exact size, concatenates the skip, and applies a block. The original
output dimensions are preserved, including odd dimensions. Minimum input size
is 16x16; planned patches are 256x256. GroupNorm does not depend on batch statistics.

The post-only model takes three channels; the paired model takes six, ordered
pre RGB then post RGB. Both use loader float32 values divided by 255, identical
targets and joint-coverage masks, and the same data splits. Their only architectural
difference is the first convolution's input channels (432 extra parameters for
paired). Exact total parameter counts are measured in the setup report.

This deliberately specifies a **custom compact encoder**, rather than the earlier
proposed ResNet-18 encoder. No pretrained encoder is used. It simplifies the
initial controlled comparison and avoids pretrained downloads. GroupNorm supports
small batches, but fit and speed on the 4 GiB GPU still require measurement.
Neither architectural novelty nor improved accuracy is established by this setup.

## Heads, targets and loss

`localization_logits` has shape Bx1xHxW. `damage_logits` has shape Bx4xHxW,
in order no damage, minor, major, destroyed. The severity head has no background
channel; the localization head decides whether a building is present.

The loader supplies `building`, `damage`, `localization_valid`, `damage_valid`
and `joint_valid`. Damage labels remain 0 background, 1..4 known severity,
255 ignored. The loss first intersects validity with joint coverage.

The total objective is the sum of three terms with unit coefficients:

1. Mean binary cross entropy over valid localization pixels.
2. Soft Dice loss over those same pixels, aggregated across the supplied batch:
   `1 - (2 * sum(p*y) + 1) / (sum(p) + sum(y) + 1)`.
3. Four-class cross entropy over valid known **building** damage pixels only;
   source labels 1..4 are translated to head indices 0..3.

Background supervises localization, never severity. Unknown building damage
still supervises localization. Ambiguous overlap severity and invalid coverage
do not enter severity loss. Ignored logits have zero loss gradient. This does
not isolate their image context: convolutions and normalization can still use
neighboring/contextual input pixels, as in ordinary masked segmentation.

If a head has no eligible targets, its loss is graph-connected zero. If the whole
batch has no supervision, `has_supervision` is false: a future training runner
must skip the optimizer step, including weight decay. It must not count skipped
microbatches as contributing to gradient accumulation. An all-background valid
patch remains a useful localization example.

Default severity weights are null (unweighted CE). Optional four positive class
weights are validated; PyTorch's weighted mean divides by the sum of target
weights. Any weighting experiment must derive weights from training data only,
record the formula, and use validation for selection. Do not tune from test class
support or results. Class imbalance remains a research problem, not something
these tests solve.

## Predictions and evaluation limits

`decode` uses localization sigmoid >=0.5, then severity argmax+1 on predicted
building pixels; remaining pixels are background0. It never gates predictions
using true building footprints. Threshold0.5 is fixed in these initial configs;
any future tuning must use validation only, before test evaluation.

`PixelMetrics` aggregates integer confusion counts with truth in rows and
prediction in columns. It reports per-class pixel precision, recall, F1, IoU,
support, and the fixed four-severity-class macro F1. False detections on true
background contribute to damage false positives. Unknown severity is excluded
from damage scoring but remains eligible for localization scoring.

A zero denominator is reported as JSON null rather than a fabricated perfect
score. If any severity F1 is undefined (neither truth nor predictions), the fixed
four-class macro is null, not an average with that class silently dropped. A class
with truth but no predictions has recall/F1 zero and undefined precision. Always
publish class support alongside these diagnostics.

For later evaluation, reconstruct each unaugmented parent's logits using the
existing patch reconstruction utility, decode once, and score with its full
validity masks. Do not average patch F1 or count overlap regions repeatedly.
The accumulator itself does not track parent IDs; the evaluation runner must
enforce one visit per parent. These are **custom pixel metrics**, not official
xView2 scores or building-instance metrics. The paper's end-to-end destroyed-
building recall/precision, object matching, confidence intervals and official
scorer compatibility remain evaluation work. Pixel results cannot substitute
for those endpoints.

## How the loader connects later

The following is the API outline for a future authorized training runner; it is
not executed by setup:

```python
model = build_model(config).to(device)
# batch comes from TorchPatchDataset using the matching post/paired mode.
tensor_batch = {k: v.to(device) for k, v in batch.items()
                if isinstance(v, torch.Tensor)}
outputs = model(tensor_batch['image'])
losses = masked_loss(outputs, tensor_batch, config['damage_weights'])
# If losses['has_supervision'] is false, skip this microbatch/optimizer update.
# Otherwise use the training runner's declared precision/accumulation policy.
```

Model construction uses the current Torch random state; set the recorded seed
before construction, as the setup check does. A seed alone does not promise
cross-device bitwise reproducibility. Config optimizer settings are proposals,
not settings applied by `build_model`. The future runner must explicitly read
them and save its full resolved configuration with every experiment.

The proposed starting microbatch is 1, with 8 supervised microbatches per update,
AdamW learning rate 1e-4 and weight decay 1e-4. These are starting choices, not
empirically optimal values. Averaging microbatch Dice/CE objectives is not
mathematically identical to computing Dice/weighted CE over one physical batch of 8;
report the accumulation convention and use it consistently for both models.

Next work is the reproducible training runner, GPU memory/precision smoke check,
then the baseline experiments. Validation controls model selection. Test remains
locked until choices are frozen. Report the curated 171/193 evaluable target pairs
and exclusions; do not claim the complete official benchmark or generalization
across independent earthquakes from this single-event test.
