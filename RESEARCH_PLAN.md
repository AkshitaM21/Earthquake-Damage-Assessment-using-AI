# Earthquake building-damage research implementation plan

Prepared 11 October 2026; status updated 13 October 2026. Full selected-subset extraction, preprocessing and split freeze completed in `data/processed/xbd_v1`. Ready counts: 2,096 train, 540 validation, 171 target test; 64 pairs remain explicitly quarantined for annotation problems, including 22 of the original 193 test members. Report this reduced evaluable target coverage and consult the dataset README and independent verification report. Model setup has passed synthetic CPU checks; no training updates or real-image model predictions have run. Hardware: GeForce RTX 2050, VRAM confirmed as 4096 MiB on 12 October 2026; paper deadline remains unconfirmed. This is a plan for research, not a claim of achieved performance.

## 1. Scope and research question

Build a reproducible system that uses paired pre/post-event satellite images to locate buildings, estimate visible damage severity, and produce maps for inspection prioritization.

Primary question: does paired-image learning improve damage assessment over a post-image-only model, particularly on a held-out earthquake event? Secondary question: what accuracy/runtime tradeoff does a compact detector offer?

Use four xBD damage categories: no damage, minor damage, major damage, destroyed. Keep background separate. Unclassified buildings are not undamaged buildings. The target represents damage assigned to building footprints, not exact pixel boundaries of cracks or rubble.

Changes needed to the abstract:
- U-Net is already a CNN architecture. Describe its CNN encoder and segmentation outputs; do not present CNN and U-Net as inherently independent systems.
- Treat YOLO as an experimental comparator or optional component until its benefit is established.
- Restrict demonstrated outputs to building damage. Roads, bridges, landslides, subsidence and rescue-route feasibility require additional labels and validation.
- Describe inspection-priority mapping as the implemented infrastructure-management application. Rescue routing and reconstruction planning remain potential applications.
- Do not equate an overhead-image label with structural safety, occupancy, repair cost, or an engineering inspection.
- Use “satellite imagery.” Rewrite methods and conclusions after experiments to match what was actually implemented.

A suitable working title is “Paired Satellite Imagery for Post-Earthquake Building Damage Assessment and Inspection Prioritization.” Novelty is not established merely by combining existing models; the contribution should be a controlled evaluation, an explicitly tested improvement, or a carefully validated application.

## 2. Dataset decision

Start with xBD, used in xView2: paired optical imagery, building polygons and damage labels. Its original paper reports 850,736 annotations; that is not a count of unique post-event buildings or image pairs. Calculate all counts from the downloaded release. Mexico-earthquake provides a clear earthquake case. Keep Palu-tsunami distinct as a compound-hazard case and do not relabel Nepal-flooding as an earthquake. Sources: [original xBD paper](https://arxiv.org/abs/1911.09296), [official baseline](https://github.com/DIUx-xView/xView2_baseline).

Acquire through the [official dataset entry point](https://xview2.org/dataset). The page did not expose readable download instructions during this research; account/access requirements and download availability must be checked manually. Record release, source URL, acquisition date, archive hashes and data-use terms. Do not assume the code license covers the imagery. Avoid repackaged augmented/resplit copies unless provenance can be verified.

BRIGHT is an extension or alternative if multiple earthquake events become central. Its standard inputs are pre-event optical and post-event SAR, so it cannot simply be passed into an RGB optical-pair model. Its paper also evaluates an optical subset including Noto. Verify actual downloadable modalities and compatible labels before selecting that external test. Source: [BRIGHT paper](https://essd.copernicus.org/articles/17/6217/2025/). Data and release instructions: [author repository](https://github.com/ChenHongruixuan/BRIGHT).

Decision gate: proceed with xBD after access and class-support audit. If one earthquake event has too few damaged examples, report that limitation, expand suitable data, or narrow the paper to a case study. Never select a test event because it produces the best score. Multiple independent earthquakes would support broader claims; one event does not.

## 3. Separate evaluation protocols

Protocol A — benchmark comparability: preserve official xBD partitions. Derive validation only from the allowed training data using spatial groups. Record exactly whether train/tier3/other subsets are used. Use official evaluation targets and scorer. Report any exclusions; a modified test set is not the original benchmark.

Protocol B — primary earthquake case study: hold out the entire Mexico-earthquake event, including every related acquisition, crop and overlapping geographic group. Train on other events; select checkpoints using separate source-event validation data. Choose validation events after inventory and before model experiments. Label this honestly as multi-hazard-to-earthquake transfer. Train a fresh model for this protocol: a checkpoint from Protocol A may already have seen Mexico.

Protocol C — optional adaptation study: if fine-tuning on some target-earthquake labels, reserve spatially separate target training, validation and test areas. Report separately from Protocol B; it is no longer zero-shot transfer.

Group overlapping scenes and repeat observations of the same area, even across differently named events. Split parent scenes/geographic groups BEFORE creating patches, crops or augmentations. A fixed 70/15/15 random image split is not the default. If geolocation is missing, disclose the inability to prove full spatial independence.

## 4. Your data-cleaning work, in order

Keep downloaded data immutable under data/raw. Write derived files under data/processed, and maintain a machine-readable exclusion/repair log. First complete a development-only pilot of about 30-50 pairs, then review the process before scaling it to the full dataset. The pilot is not an evaluation set.

1. Inventory. Create one manifest row per pre/post pair. Record identifiers, event, acquisition dates where available, original split, file paths, dimensions, channel count, geolocation/CRS/GSD where provided, polygon counts, per-class building counts, and file hashes. Distinguish number of files, pairs, annotations, unique buildings where identifiable, and building pixels.
2. Pair and decode. Match exact parent identifiers, not folder order. Check missing/duplicate images and labels, corrupt files, inconsistent dimensions and label schemas. Quarantine failures without deleting originals. Preserve valid all-background tiles.
3. Deduplicate and group. Use file hashes for exact duplicates, decoded-image hashes for re-encoded duplicates, and geographic overlap plus similarity screening for near duplicates. Manually review candidates. A perceptual hash alone cannot prove independence. Resolve cross-partition duplicates without silently modifying official evaluation data; report benchmark contamination and use the separate clean protocol.
4. Validate polygons. Check coordinate system, in-bounds vertices, nonzero area, invalid rings, overlaps, repeated IDs and missing subtype labels. Log any clipping or geometry repair, with before/after images. Flag conflicting overlaps; do not let arbitrary rasterization order choose their class.
5. Check alignment. Inspect paired-image flicker/checkerboards and footprint overlays across events, damage classes, dense areas and image edges. Measure residual offsets on stable landmarks where feasible. Learn any quality thresholds from development data. Do not warp collapsed buildings back into their original appearance. Apply and record transforms consistently, interpolating imagery appropriately and categorical masks with nearest-neighbor methods.
6. Audit image quality. Flag cloud, shadow, blur, missing pixels, radiometric differences and large seasonal/temporal changes. Retain difficult but valid examples. Distinguish unreadable data from challenging data. Exclusions must be predefined and independent of model errors. Report usable coverage and results on retained quality strata.
7. Create targets. Internal damage mask: 0 background, 1 no damage, 2 minor, 3 major, 4 destroyed, 255 ignore. Use a separate binary localization mask and instance-ID map. An unclassified building may supervise localization if its footprint is valid, but not damage severity. Missing subtype in a pre-event footprint is not a post-event damage label. Preserve holes and instance identities. Record rasterization conventions.
8. Freeze splits. Produce separate split files for each protocol. Include parent tile, event and geographic group. Assert no group intersects partitions under Protocol B. Keep test labels out of model development; dataset-integrity audits may precede freezing, but must not optimize prediction quality.
9. Patch only after splitting. Begin with native-resolution 256 x 256 crops. Preserve offsets and parent identities. Use synchronized spatial transforms on both images and masks. Do not shrink a whole scene just to fit memory. Reconstruct full parent scenes for evaluation so overlapping patches are not counted twice.
10. Normalize and balance. Use fixed pretrained normalization or statistics estimated from training only. Compute class weights from training only, cap extreme weights, and test weighted loss versus sampling as separate choices. Never rebalance validation/test. Avoid synthetic damage in evaluation.
11. Visual review. Supply 50 reproducibly sampled development overlays, stratified by event/class/quality, plus all flagged cases. Record sample seed and selection rules. Include tiny and touching buildings, severe damage and uncertain labels. Keep semantic relabeling separate from geometric fixes; ambiguous labels require documented independent review, not model predictions as authority.

Official scoring requires a separate export compatible with official targets. Do not feed the internal ignore value into a scorer that expects only 0-4 or silently convert unknown damage into no damage.

## 5. What you hand back for my review

- Completed manifest and event-by-class counts, before and after cleaning.
- Pairing errors, exact/near duplicate groups and geographic overlap report.
- Cleaning script/notebook, configuration, package versions and random seeds.
- Exclusion/repair log with reason, evidence and affected IDs.
- Proposed split files for both protocols; no patch-level random splits.
- Image/polygon/mask overlays and alignment notes.
- Summary of licenses, missing metadata and unresolved uncertainties.

I will review pairing, data lineage, class mapping, masks, ignore handling, spatial leakage, exclusions and reproducibility. Gate to full training: every unresolved serious error must be corrected or explicitly excluded with a documented reason. A review of samples cannot guarantee all labels are correct; record what was audited and remaining uncertainty.

Templates in this folder remain empty headers, not fabricated data. Implemented scripts and measured reports are documented in README.md and the versioned output directories.

## 6. Build sequence and RTX 2050 settings

VRAM is confirmed at 4 GB; check available RAM, free storage and CUDA compatibility before model setup. Proposed training stack: Python, PyTorch and a compact U-Net implementation. The implemented preprocessing stack and its measured versions are recorded in the dataset run.json. Pin a clean tested training environment when model implementation starts.

Initial engineering settings, not literature performance claims:
- 256 x 256 native-resolution crops; batch 1 or 2, based on measured peak memory.
- Mixed precision where stable; gradient accumulation toward effective batch 8.
- Implemented setup amendment (13 October): custom compact U-Net encoder widths 16/32/64/128/256 with GroupNorm, initialized from scratch. Matched post-only and six-channel early-fusion variants are implemented. The earlier ResNet-18 proposal is deferred; no pretrained encoder is used. See MODEL_README.md. Any encoder comparison requires a separate controlled experiment.
- Freeze pretrained batch-normalization statistics or test a batch-independent alternative when batches are tiny. Accumulation does not make batch-normalization see larger batches.
- AdamW learning rate 1e-4 and weight decay 1e-4 as initial proposals. Use a small, logged validation-only search; these values are not optimality claims.
- Pilot 100 training steps to measure memory and throughput. Set epoch/step budget and early-stopping rule from development runs, then fix equal comparison budgets. Do not invent wall-clock training estimates.

Implementation order:
1. Dataset loader and meaningful checks for pair alignment, masks and split leakage.
2. Metric tests: perfect predictions, all-background output, a missed destroyed building, a false positive, and unknown damage. Compare the benchmark adapter with the pinned official scorer.
3. Overfit a few training tiles as a diagnostic only. This score is never a reported test result.
4. M0: constant majority damage baseline with ground-truth footprints (oracle classification diagnostic), plus an all-background segmentation baseline. Label their purposes explicitly.
5. M1: compact post-image-only U-Net baseline, with localization and severity outputs.
6. M2: six-channel early-fusion U-Net on the paired RGB images.
7. M3: shared-weight Siamese encoder, pre/post feature fusion, and U-Net-style decoder. A localization head uses pre-event features; a four-class damage head uses paired features. Use BCE+Dice for localization and masked weighted cross-entropy for damage as a transparent starting point. Ignore unknown severity.
8. Controlled ablations: post-only versus paired; early versus Siamese fusion; unweighted versus weighted loss. Keep splits, backbone scale, training budgets and evaluation consistent. Use three fixed seeds for final baseline and selected model when feasible; disclose single-seed results if constrained.
9. Optional YOLO experiment after the main model works. Derive boxes from polygons with provenance. A practical pipeline is pre-event building detection followed by a paired-crop damage classifier. Compare end-to-end missed-building damage performance and runtime. A post-event damage detector may miss buildings that have disappeared. Stock RGB YOLO does not automatically accept six-channel paired input. Pin variant, input design and license when chosen.

Do not automatically ensemble. If fusion is tested, define it precisely, tune weights only on validation, and count the cost of every component. The paper may conclude that the simpler model is preferable.

## 7. Evaluation and honest interpretation

Benchmark metric: score = 0.3 x localization F1 + 0.7 x harmonic mean of four damage-class F1 values. Follow the actual reference implementation, including predicted-localization gating and target-building masking; it is not ordinary accuracy or arithmetic macro-F1. Source: [official xView2 scoring code](https://github.com/DIUx-xView/xView2_scoring/blob/master/xview2_metrics.py).

Report these complementary results:
- Pixel localization IoU/F1 and each damage class precision, recall, F1 and support.
- Arithmetic damage macro-F1 separately from harmonic damage F1; state background/ignore treatment.
- Building-instance evaluation: freeze one-to-one IoU matching (proposed threshold 0.5) using geometry without class, then assign severity and count mismatches, unmatched predictions and missed buildings. Report touching-building merge/split failures. Predefine treatment of unknown-label footprints.
- Primary Protocol B endpoint: end-to-end destroyed-building recall, with destroyed precision and four-class instance macro-F1 alongside it. Localization misses count against damage performance; never report classification on detected buildings alone as system accuracy.
- Confusion matrices, per-event metrics, and event-balanced averages when multiple events are tested. For absent classes, state undefined support and averaging rules; never silently omit them to raise scores.
- Oracle-footprint classification as a separate diagnostic only.
- Three-seed mean and standard deviation; paired spatial-block bootstrap confidence intervals for model differences. Pixel-wise bootstrap is inappropriate. A within-event interval does not establish generalization to all earthquakes.
- Confidence calibration on validation data; Brier score/reliability plots and error-versus-coverage if deferring uncertain predictions. Report abstention coverage and full-coverage performance.
- Full-image inference latency, throughput, peak GPU memory, hardware, resolution, precision mode and preprocessing/postprocessing costs. Include all ensemble/model costs. Separate compute latency from satellite acquisition delay.

Select models with a predeclared validation objective; use the test only for the final frozen comparison. Keep all runs, failures and seeds. If an implementation bug requires retesting, record what changed and whether test information influenced it. Do not choose test thresholds, hide bad seeds, relabel errors after viewing predictions, or handpick attractive maps.

## 8. Verified literature values — context, not promised targets

| Source and setting | Published quantity | Interpretation |
|---|---|---|
| Original xBD paper, localization baseline | Building IoU 0.66 | Localization only |
| Gerard, Borne-Pons and Sullivan, simplified baseline, Table 3 | Composite score 0.73 +/- 0.01 | Three repetitions in that study's xBD setup |
| Same study, evaluated winning ensemble, Table 2 | Composite 0.804; localization F1 0.862; damage F1 0.779 | Ensemble under that study's evaluation |
| BRIGHT, cross-event ChangeMamba | Zero-shot mIoU 39.38%; one-shot 43.23% | Different modalities, labels and protocol |

Sources: [xBD paper](https://arxiv.org/abs/1911.09296), [strong-baseline study](https://arxiv.org/html/2401.17271v1), [BRIGHT Section 4.6](https://essd.copernicus.org/articles/17/6217/2025/).

The strong-baseline study also investigates spatial/event overlap. Its values are not universal earthquake targets. Never compare an xBD composite score directly with IoU, object F1 or BRIGHT mIoU. Create a literature ledger recording version, table, modalities, split, averaging, seeds, ensembles and use of oracle footprints. Distinguish published results from our reproduced results. Success means a valid experiment and supported conclusion; improvement is a hypothesis, not a requirement imposed on the data.

## 9. Infrastructure-management output

Export per-building predictions, class probabilities, acquisition dates, uncertainty/review status and model version. Use GeoJSON/GeoPackage only when a verified geospatial transform exists; otherwise produce pixel-coordinate overlays explicitly labeled as such. Never invent geographic coordinates from filenames.

Show pre/post imagery, damage overlay, predicted counts by area and an inspection-review queue. Use validation-calibrated confidence where available and mark uncertain cases. Do not interpret softmax as a probability that a building is safe. Any importance weight for hospitals or other assets must come from real asset data and a documented rule. Avoid invented repair costs or road passability. A dashboard is supplementary; scientific evaluation comes first.

## 10. Phased schedule and paper outputs

Tentative effort, contingent on deadline, access and the GPU pilot:
- Week 1: dataset access, inventory, protocol draft and development cleaning pilot; you prepare, I review.
- Week 2: full reproducible cleaning, split freeze, loader and metric validation.
- Week 3: post-only and paired baseline training, memory/runtime measurements.
- Week 4: selected Siamese model, focused ablations and repeated seeds.
- Week 5: frozen final evaluation, uncertainty and failure analysis; YOLO only if time remains.
- Week 6: maps, manuscript, reproducibility bundle and final claim audit.

If time is short, reduce model variants, not the integrity of splits and evaluation. Deliver dataset flowchart, class counts, architecture description, reproducible configuration files, run ledger, predictions, result tables, uncertainty intervals, representative successes/failures, and explicit limitations. Raw-data redistribution depends on its terms.

Patch indexes, loaders, model setup and the training runner are implemented. Ten model tests, five runner tests, and four RTX 2050 synthetic optimizer/memory cases passed; see MODEL_README.md and TRAINING_README.md. Synthetic optimizer updates were discarded; no satellite-data training or real-image predictions have occurred. The fixed initial checkpoint-selection rule is maximum validation four-severity pixel macro F1 at threshold 0.5, with earliest checkpoint retained on ties. This development rule is distinct from the paper's final building-level endpoint. Immediate next action: development training pilots, followed by the predeclared baseline experiments. Object-level evaluation and official scorer compatibility are still outstanding. Preserve quarantined membership records and report reduced evaluable test coverage. No measured performance result should appear in the abstract until that result exists and its evaluation conditions are recorded.
