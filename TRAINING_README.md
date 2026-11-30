# Training runner and GPU readiness

Current update: the authorized real-data one-epoch pilots are now underway,
post-only followed by paired. See `outputs/pilot_pair_v1/runs.json` and the
per-run `status.json` for their actual state. `run_pilots.py` runs them sequentially
and saves console logs. `summarize_pilots.py --watch` is running separately to
write `outputs/pilot_pair_v1/RESULTS.md` after completion or a recorded failure.
Do not rerun either pilot into its existing directory. The GPU-readiness account
below describes the completed synthetic stage before these launches.

The runner is implemented and has passed synthetic correctness tests. The RTX
2050 has completed synthetic optimizer/memory checks. No real imagery has been
used for model training or predictions in this stage, no test imagery was opened,
and no synthetic trained weights were retained. Synthetic losses are not research
accuracy and must not be reported as dataset results.

## Files

| File | Responsibility |
| --- | --- |
| `train_model.py` | Explicit training command, frozen provenance, epoch logs, checkpoint selection/resume |
| `xbdtrain.py` | Deterministic setup, masked training/accumulation, full-parent validation, checkpoint I/O |
| `check_gpu_training.py` | Synthetic-only CUDA memory and optimizer test for both models and precision modes |
| `tests/test_training_runner.py` | Correct accumulation, empty-batch handling, exact CPU resume, test-split rejection, reconstruction scoring |
| `outputs/gpu_training_check_v1/checks.json` | Actual measured GPU probe report and code/config hashes |

All five runner tests passed. An initial sandbox run could not write a Windows
temporary checkpoint; the same tests passed outside the sandbox. The GPU probe
passed in the sandbox. No model correctness failure was hidden by that rerun.

## Measured GPU check

RTX 2050, approximately 4096 MiB total VRAM; installed PyTorch 2.5.1+cu121.
Every case used synthetic 256x256 inputs, microbatch 1, accumulation 8, and 16
microbatches: two AdamW optimizer updates. All four cases had finite updated
parameters and zero AMP overflow skips.

| Mode | Precision | Peak PyTorch allocated MiB | Peak PyTorch reserved MiB |
| --- | --- | ---: | ---: |
| Post-only | float32 | 175.34 | 256 |
| Post-only | mixed float16/float32 | 154.71 | 204 |
| Paired | float32 | 176.85 | 256 |
| Paired | mixed float16/float32 | 156.29 | 204 |

These allocator counters exclude other applications and some driver/context
memory. They are not total system GPU usage. The measurements show that this
particular synthetic workload fits; they do not guarantee every future workload
or certify numerical accuracy of mixed precision. The short timings in JSON are
not a controlled speed comparison (initialization/warm-up and case order differ).
Full-image validation keeps reconstructed logits on CPU, rather than passing a
1024x1024 image through the GPU model at once.

## Training behavior

The entry point only constructs training and validation datasets, with their
existing file/hash checks. Test data cannot be supplied to the validation helper.
The paired/post mode comes from the selected config; raw data and masks are not
modified. Training visits every indexed patch once per epoch, with seeded parent
group shuffling and synchronized augmentation. Validation is unaugmented.

The runner applies the config's proposed AdamW learning rate/weight decay and
effective batch size. It currently accepts microbatch 1, workers 0, and 256x256
patches. `--amp` explicitly selects CUDA mixed precision; otherwise float32 is
used. There is no scheduler, early stopping, automatic hyperparameter search,
automatic class weighting, or pretrained download. Record planned epochs before
launching both baseline experiments and give them the same budget.

Losses are averaged equally over supervised microbatches. Ignored microbatches
do not advance accumulation. A final short accumulation window is divided by its
actual supervised count, not eight. An entirely ignored epoch fails without any
optimizer update/weight decay. AMP overflows skipped by GradScaler are logged
separately from successful updates. Nonfinite loss aborts; float32 nonfinite
gradients also abort. Training loss is an average of microbatch objectives, not
a pixel-weighted full-image score.

Validation reconstructs every parent's complete logits exactly once and applies
the full masks. Confusion counts are aggregated over pixels, not averaged patch
F1 scores. The fixed initial checkpoint-selection rule is highest validation
four-severity-class **pixel macro F1**, at localization threshold 0.5; ties keep
the earlier checkpoint. An undefined selection score fails explicitly rather
than switching metrics. This rule is recorded before training in `resolved.json`.
It is a development selection rule, not the paper's final building-level endpoint
and not an official xView2 score. Building-level evaluation remains to implement.

## Reproducibility and recovery

Each run saves `resolved.json` with the full config, precision/device, epoch
budget, Python/Torch versions, GPU name, source hashes, and frozen index hashes.
Each completed epoch has an `epoch_NNN.json` training/validation record.
`last.pt` saves model, AdamW state, scaler state, epoch, best score, Python/Torch
RNG state and CUDA RNG state. `best.pt` stores the selected validation checkpoint.
Both are written to temporary files and atomically replaced. Old experiment
directories are refused unless `--resume` is specified.

Resume requires identical recorded provenance, including the planned epoch
budget. Recovery restarts after the last complete epoch; a partial epoch is
replayed. Do not treat a partial epoch JSON or `best.pt` written just before an
interruption as proof that `last.pt` committed that epoch. Use its saved epoch.
The current augmentation/sampler use explicit seed+epoch generators and do not
consume global NumPy RNG during training. Future stochastic components must
extend checkpoint state if they introduce other random generators.

Deterministic algorithms are requested, TF32 is off, cuDNN benchmarking is off,
and the CUDA workspace setting is set before Torch import. An unsupported
deterministic operation fails rather than silently relaxing this policy. The
checkpoint test reproduced the next CPU update exactly; this does not promise
bitwise equivalence across hardware, PyTorch versions, or future changed code.
The environment remains the existing installation, not a new clean environment
lock. Record a clean tested training environment before final reproducibility
claims.

## Commands (not launched on the satellite dataset yet)

From the project directory, a one-epoch development pilot would be:

```powershell
python train_model.py --config configs/model_post_v1.json --out outputs/train_post_pilot_v1 --epochs 1 --device cuda --amp
python train_model.py --config configs/model_paired_v1.json --out outputs/train_paired_pilot_v1 --epochs 1 --device cuda --amp
```

These commands really train on the full frozen training split and validate on
the full validation split. One epoch is a pilot, not sufficient evidence of model
convergence or a final paper comparison. Run sequentially on this GPU. Do not
choose the final budget or model using test results. Resume an interrupted pilot
by rerunning its exact command with `--resume`. A pilot stopped before completing
its first epoch has no resumable checkpoint; preserve the failure record and use
a new run directory for the retry.

To repeat synthetic checks, use a new probe output directory:

```powershell
python -m unittest discover -s tests -p test_training_runner.py -v
python check_gpu_training.py --out outputs/gpu_training_check_v2
```

Remaining work: run and assess development pilots, execute the predeclared
baseline experiments, implement building-level evaluation and uncertainty, then
perform the frozen test comparison and write the measured results. No accuracy
percentage or improvement is known yet.
