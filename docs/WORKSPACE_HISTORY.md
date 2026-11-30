# Earthquake building-damage assessment: research workspace

An inference-only [data flow demonstration](DATAFLOW_README.md) now runs paired imagery through the saved U-Net into stitched predictions, spatial TIFF exports and a [visual review gallery](outputs/dataflow_demo_v1/index.html). Two fixed-seed validation examples completed. This establishes executable data flow, not improved accuracy; YOLO remains unimplemented.

This project studies damage assessment from pre/post-event satellite imagery. The code extracts verified originals, validates annotations, creates full-resolution masks and freezes reproducible dataset manifests. Compact post-only and paired U-Nets, masked losses, pixel diagnostics and a training runner are implemented. Both authorized one-epoch satellite-data pilots are complete. Validation damage macro F1 is 0.0738 (post-only) and 0.0731 (paired), with zero recall for minor, major and destroyed classes. These are failed preliminary validation results, not demonstrated earthquake assessment accuracy. Target-test inference has not been performed.

## Supervisor review paper — 14 October 2026

The [revised paper](outputs/paper_revision_v1/Mitra_NITCon2027_Supervisor_Review.docx) uses the supplied draft's formatting and author details. It includes actual methods, results, failure analysis, figures and references. Read [review notes](outputs/paper_revision_v1/REVIEW_NOTES.md) before submission; final conference formatting is not verified.

`deadline_diagnostics.py` produced [bounded diagnostic evidence](outputs/deadline_diagnostics_v1/report.json). The sampled severity heads predicted only no damage, even before localization gating. A separate four-training-patch memorization check reached macro F1 0.8856 on those same fitted patches; this is not validation or test accuracy. Synthetic batch-size timing is compute-only. No additional full training run was launched. `prepare_paper_revision.py` records template evidence, `build_supervisor_paper.py` builds the measured paper, and `export_paper_pdf.ps1` exports a read-only Word PDF for internal visual QA. Original source documents and model checkpoints remain unchanged.

The detailed scientific plan is in [RESEARCH_PLAN.md](RESEARCH_PLAN.md). Your hardware is an RTX 2050; 4 GB VRAM (4096 MiB) was confirmed from your nvidia-smi screenshot. Preprocessing here runs on the CPU and processes images individually.

## Current dataset status — 13 October 2026

Full selected-subset preprocessing and independent verification are complete in [data/processed/xbd_v1](data/processed/xbd_v1/README.md). The frozen manifest contains 2,807 ready pairs (2,096 train / 540 validation / 171 test) and 64 explicitly quarantined annotation failures. All 193 target-test memberships remain recorded; only 171 are currently evaluable. `verification.json` records the passed checks for all ready outputs and split membership. [Patch indexes and CPU data loaders](data/indexes/xbd_256_v1/README.md) provide 33,536 train / 8,640 validation / 2,736 test patches, with no image duplication.

[Model setup and code explanation](MODEL_README.md) documents both approximately 1.96-million-parameter networks, their input/output contracts, masked losses, configuration files and evaluation limitations. Ten model tests and both 256x256 synthetic CPU forward/backward checks passed; measured results are in [the setup report](outputs/model_setup_v1/checks.json). The [training runner and GPU readiness guide](TRAINING_README.md) documents the implemented runner, five passed runner tests, and four passed RTX 2050 synthetic optimizer/memory checks. Development pilots are complete; further optimization remains future work. Building-level evaluation and official scorer compatibility remain separate work; the implemented pixel diagnostics do not replace them.

The sections below preserve earlier commands and explain the code. Do not rerun completed commands into existing folders. The final preprocessing section and dataset README supersede earlier pilot-only status statements.

## Earlier step: inspect the six-part GeoTIFF download

Your archive preview showed `.tif` images under `geotiffs/hold/images`. GeoTIFF support is now implemented; use the current pilot commands below after extraction. First run this standard-library-only inventory command in PowerShell:

```powershell
cd "C:\Users\mitra\Documents\NitCon Project"
python .\inspect_archive.py --parts "C:\Users\mitra\Downloads\NitCon Dataset" --out ".\outputs\archive_inventory_v1"
```

`inspect_archive.py` reads `aa` through `af` as one stream, decompresses sequentially and records archive entries without saving their contents. It writes only `inventory.csv` (member paths/types/sizes) and `summary.json` (counts, uncompressed sizes, example paths and scan status). No merged archive is created and no image or model is loaded. The output folder must be new and outside the download folder.

Unlike the 40-entry preview, this scans the archive to its end; it may take a while because later entries require decompressing earlier data. Progress is printed during reads. Keep PowerShell open. If interrupted or an error occurs, the reports are incomplete and must not be treated as a complete inventory. Choose a new output folder for a restart. This listing is not an independent full gzip/checksum validation; the earlier matching SHA-1 checks establish download integrity.

This inventory and its review are complete. Directory names are reported literally (`hold` is not silently renamed). Three in-memory tests cover joined streams, split compressed archives and unsafe member paths.

## What is implemented now

### Visual review of the extracted GeoTIFF pilot

`review_pilot.py` creates 40 full-resolution four-panel PNG sheets and an HTML gallery from the extracted pilot. It verifies source hashes, reads the int16 GeoTIFFs, checks values are within 0..255, and converts only display copies to uint8 without stretching. Channel order is preserved. It draws original polygon outlines, including holes, over pre/post images; it does not repair annotations or produce training targets. Lines outside the image are naturally outside the display canvas, and those geometries are logged for review.

```powershell
python -m pip install -r requirements-geotiff-review.txt
python .\review_pilot.py
```

The generated `outputs/visual_review_v1/index.html` gallery can be opened in a browser. Each sheet shows pre-image (top left), post-image (top right), pre-footprints (bottom left) and post-damage labels (bottom right). Click a sheet to zoom. `review.csv` is the worksheet to fill in; `geometry_flags.json` records every flagged building UID and bounds. The earlier extraction checker stopped after the first geometry error per annotation file, while this review renderer logs every flagged object.

Review 5-10 pairs first, including flagged examples. In `review.csv`, enter `good`, `shifted` or `uncertain` under alignment; `clear`, `obscured` or `mixed` under visibility; and `plausible`, `needs_review` or `uncertain` under annotation_review. Add concrete notes and your name. Assess alignment of pre-footprints on pre-images and post-footprints on post-images separately, then compare dates. Flag uncertain damage labels without changing them. A footprint assigned to a collapsed building can legitimately cover rubble or empty space in the post-image.

Do not assume an out-of-bounds polygon is wrong: a building can cross a tile edge. We will choose and document a rasterization boundary policy after inspecting the flagged cases. `run.json` indicates whether gallery generation completed. If interrupted, use a new output name with `--out`; partial galleries are not complete. Raw images and labels stay unchanged. This remains a development review, not model evaluation.

### After the GeoTIFF inventory: extract a small development pilot

The observed archive contains `tier1`, `tier3`, `test` and `hold`. Use the new standard-library script to extract **40 complete tier1 pre/post image-and-label pairs**, excluding Mexico-earthquake. It preserves original GeoTIFF bytes and paths and does not convert images or run ML.

```powershell
cd "C:\Users\mitra\Documents\NitCon Project"
python .\extract_pilot.py
python .\extract_pilot.py --extract
```

The first command prints the proposed extraction size without writing anything. The second performs the extraction into `data/raw/xbd_pilot_v1`. Sampling uses a fixed seed and rotates across eligible events; it is not a representative evaluation set or a damage-class-stratified sample. The script requires all four files per pair, rejects duplicate member names, and never extracts hold/test. The selected Mexico event remains excluded for the proposed transfer experiment.

Archive reading is sequential, so the extraction can take time even for a small output. Only selected files are saved; no merged archive is created. The script checks space before starting, compares source sizes/timestamps with the inventory, uses bounded reads, validates member paths/types/sizes and refuses existing output directories. `extraction.json` records selection, inventory hash, source part metadata and SHA-256 of extracted files. Metadata checks are not a substitute for the earlier archive checksums. On failure, retain the incomplete log, and use a new output folder (`--out`) after investigating; there is no automatic resume or overwrite.

When the script reports completion, send its output for review. The `xbdprep` commands now support `.tif` and `tier1`; use the explicitly documented boundary policy below. Four synthetic tests cover selection exclusions, duplicate rejection and exact/truncated copy behavior. No real extraction was performed while preparing this script.

| Command | Purpose | Reads | Creates |
|---|---|---|---|
| `audit` | Check original files and count labels | Extracted xBD images and JSON annotations | Manifest, issues, exact duplicates, event counts, metadata |
| `select` | Choose a reproducible development review pilot | Audit report | Selected manifest and sampling record |
| `render` | Make explicit review targets and visual comparisons | Selected original pairs | Masks, instance maps, overlays and review checklist |

All three steps require a command from you. Opening this folder or importing the package performs no data processing. Each command requires a **new output directory** and refuses to overwrite an existing run. Raw files are opened only for reading. An output inside the raw dataset is rejected.

**Stop after reviewing the pilot.** We will inspect the actual release, corrections, spatial groups and split rules before implementing the training pipeline. This is the first working preprocessing stage, not a complete implementation of the research paper.

## Folder layout

```text
NitCon Project/
  README.md
  RESEARCH_PLAN.md
  requirements-preprocess.txt
  xbdprep/
    __init__.py          # Tool version
    core.py              # File IO, validation, hashing and rasterization
    __main__.py          # audit/select/render command-line interface
  tests/
    test_preprocessing.py # Invented tiny examples; no ML
  data/raw/xBD/          # Your extracted dataset; excluded from Git
  outputs/              # Generated reports; excluded from Git
  *_template.csv        # Earlier empty research record templates
```

The actual archive may contain an extra `xbd` or `train` folder. That is fine: the audit recursively searches under the supplied `--raw` directory. It expects each collection to have sibling `images` and `labels` folders:

```text
data/raw/xBD/train/images/event-name_00000000_pre_disaster.png
data/raw/xBD/train/images/event-name_00000000_post_disaster.png
data/raw/xBD/train/labels/event-name_00000000_pre_disaster.json
data/raw/xBD/train/labels/event-name_00000000_post_disaster.json
```

The training partition must have its original name (`train` or `tier3`) in the path for automatic pilot selection. Unknown layouts are reported rather than silently interpreted. No archives are automatically extracted or deleted.

## Setup, when you are ready

Run these commands from PowerShell in the project directory. **They are instructions for later; no dependency installation or dataset run was performed when this code was written.** A separate environment avoids changing other projects.

```powershell
cd "C:\Users\mitra\Documents\NitCon Project"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-preprocess.txt
.\.venv\Scripts\python.exe -m xbdprep --help
```

Use Python 3.12 for the tested environment. Dependencies are NumPy (arrays), Pillow (images), Shapely (geometry), and tifffile (GeoTIFF decoding). There is no PyTorch, TensorFlow, YOLO, cloud service, or model download dependency. Installation needs internet access; the preprocessing commands do not.

## Step 1: audit the extracted data

```powershell
.\.venv\Scripts\python.exe -m xbdprep audit --raw ".\data\raw\xBD" --out ".\outputs\audit_v1"
```

The audit reads all matching files beneath `--raw`. On a 51 GB archive's extracted contents, hashing and image decoding can take substantial disk IO. No runtime estimate has been measured. It does not load the complete dataset into memory. Progress prints every 100 pairs. A later run needs a new output name, such as `audit_v2`.

How it works:

1. Discover both PNG images and JSON labels, including orphan labels. Group by collection plus exact pair filename, not filesystem order. Identical pair names in different archive partitions remain separate records.
2. Require exactly one pre-image, post-image, pre-label and post-label. Missing or ambiguous files block that record.
3. Record SHA-256 hashes for all four files. Fully decode RGB images, check equal dimensions, and compute a decoded-pixel hash. This also identifies exact pixel copies saved with different file encodings.
4. Read `features.xy` and parse each polygon's `wkt`, `properties.uid` and post-event `properties.subtype`. Validate polygon type, bounds, area, topology, and repeated building IDs. No automatic repairs, clipping, relabeling or deletions are made.
5. Count pre/post annotations and damage categories. Keep metadata verbatim in `metadata.json`; do not invent CRS, geolocation, acquisition dates or ground sampling distance.
6. Write reports even when individual records fail. A successful command means a report was written, **not that all data passed**.

Read these files:

- `summary.json`: pairs, blocked records, and event/partition annotation counts. Counts from blocked records can be incomplete. These are annotation counts, not unique buildings across repeated scenes.
- `manifest.csv`: paths, source hashes, dimensions, counts and flags. `needs_visual_review` is not approval for training.
- `issues.csv`: errors and review warnings. Unknown damage is a warning, not an automatic exclusion.
- `duplicates.csv`: exact file and decoded-image matches, including cross-partition matches. Empty does not prove spatial independence.
- `unrecognized_files.json`: PNG/JSON files that do not match expected naming/layout. Inspect this before trusting completeness.
- `metadata.json`: metadata retained separately for later geographic/acquisition analysis.
- `run.json`: versions, Python source-file hashes, raw root and manifest hash.

## Step 2: select a review pilot

```powershell
.\.venv\Scripts\python.exe -m xbdprep select --audit ".\outputs\audit_v1" --out ".\outputs\pilot_v1" --count 40 --seed 2026
```

The selection uses nonblocked `train`/`tier1`/`tier3` records only and excludes `mexico-earthquake` by default to protect the proposed zero-shot target. Add `--exclude-event another-event` to protect other planned targets as well. Test, holdout, validation and unknown partitions are not eligible.

Sampling rotates through events and shuffles records within each event with a fixed seed. It is **event-balanced approximately, not damage-class-stratified**, and might miss rare classes. We will add explicitly recorded rare-class/quality examples after examining the counts. Fewer than 40 eligible records yields a smaller sample, documented in `run.json`. Repeated images may appear; duplicate filtering requires human review and is not silently performed.

`selection.csv` identifies the exact chosen records; `run.json` records source-manifest hash, selection hash, seed and exclusions. This step creates **no train/validation/test split**. The earlier `split_template.csv` remains a manual planning aid.

## Step 3: explicitly generate review masks and overlays

Run only after checking the audit and selected records:

```powershell
.\.venv\Scripts\python.exe -m xbdprep render --selection ".\outputs\pilot_v1" --out ".\outputs\review_v1"
```

Every source file is checked against its audit hash before use. Edited images or labels require a fresh audit and selection. The code rasterizes validated polygons at native image dimensions; it does not resize source data, register images, augment samples or create training crops.

One output folder per record contains:

| File | Meaning |
|---|---|
| `pre_building.png` | Binary pre-event footprint mask: 0 background, 1 building |
| `post_building.png` | Binary footprint mask from the post annotation file |
| `damage.png` | Categorical damage targets using the values below |
| `pre_instances.npy`, `post_instances.npy` | `uint32` instance IDs; 0 background |
| `instances.json` | Maps each image's local instance IDs to original building UIDs |
| `review.png` | Pre/post raw images above their respective annotation overlays |

The masks contain small integer class values, so an ordinary image viewer may show them as nearly black. Use the colored overlay for visual review; never replace the numeric masks with the visualization. Instance IDs are local to each image: use UIDs for correspondence, not equality of local numbers.

| Damage value | Meaning | Overlay color |
|---|---|---|
| 0 | Background | Original image |
| 1 | No damage | Green |
| 2 | Minor damage | Yellow |
| 3 | Major damage | Orange |
| 4 | Destroyed | Red |
| 255 | Unknown/unclassified severity | Purple |

Missing post-event subtype and recognized unclassified values become 255, **not no damage**. Their valid footprints remain building targets. Unknown label spellings block the record instead of being guessed. Missing pre-event subtype is normal because pre-event annotations describe footprints, not future damage.

Rasterization uses polygon inclusion at pixel centers `(x + 0.5, y + 0.5)` including the boundary. Polygon holes are preserved. Any overlapping instance pixels or polygon with no covered pixel centers blocks that pair for review. We do not overwrite one building with another based on annotation order. This conservative behavior can flag legitimate edge cases; the appropriate policy will be documented after inspection.

`review.csv` records rendered/blocked status. Fill in `human_decision` and `review_notes` here. Do not edit hashed manifests in place. A blocked render can leave partial artifacts after an IO failure; only `rendered` rows have completed output, and even those still require human review. These masks are **internal review targets**, not verified official benchmark targets.

## What to look for, and what to send back

Check whether polygons sit on buildings in both images, damage colors match the source annotations, image pairs show the same place, and severe shifts, clouds or shadows obstruct inspection. Check small buildings, touching buildings and empty tiles too. A visual check can identify suspicious labels; it does not prove structural damage severity from an overhead image.

Return the audit folder, pilot selection, review CSV, and selected review PNGs. Keep raw imagery in its existing location. Record any proposed correction in `cleaning_log_template.csv` with reason and evidence; do not modify the download. We will review unknown labels, invalid geometry, duplicates, alignment and class support before proceeding.

## Deliberately deferred until data review

- Geographic overlap/near-duplicate detection and acquisition-based spatial grouping. Exact hashes alone do not prevent leakage.
- Image registration, cloud screening, label corrections and quality thresholds.
- Official benchmark partitions versus the independent earthquake-transfer protocol.
- Frozen split validation, native-resolution training patches, normalization and class weights.
- Model definitions/training, model evaluation, calibration, YOLO comparisons and application UI.

Metadata is preserved for these next steps, but the current code does not interpret it as verified georeferencing. It does not claim to have cleared the dataset for research. No accuracy values are generated.

## Code walkthrough

`core.py` holds reusable functions. `sha256` fingerprints inputs in chunks; `source_path` resolves paths within the dataset; `new_output` protects the source tree and previous runs; `image_info` decodes images; `load_features` validates pixel polygons and severity; `rasterize` creates categorical and instance arrays.

`__main__.py` connects those functions to three independent commands. `audit` writes the data inventory, `selection` picks the pilot, `panel` creates display-only colors, and `render` produces review files. `provenance` records the tool, dependencies and source-code hashes. The CLI has no automatic chaining, background processing or model calls.

`test_preprocessing.py` uses temporary, invented 12 x 12 images to exercise missing files, invalid polygons, unknown severity, holes, overlaps, tiny polygons, exact duplicates, holdout exclusions, reproducible sampling, changed-input detection and source-file preservation. These test fixtures are not research data and must never be cited as model evidence.

To repeat these software checks (no ML):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Verification on 11 October 2026: **12 synthetic tests passed** using Python 3.12.6 and the dependency versions in `requirements-preprocess.txt`. The first sandboxed attempt failed because Windows denied access to temporary test folders; the rerun outside that sandbox passed. No real xBD data, training, inference or GPU workload was used. Compatibility with your downloaded archive is still unverified.

## Research references and limits

The expected annotation keys were checked against the [official xView2 preprocessing source](https://github.com/DIUx-xView/xView2_baseline/blob/master/model/process_data.py). This project uses independent validation and sampling logic; the downloaded release still needs inspection. Data context: [original xBD paper](https://arxiv.org/abs/1911.09296). Future benchmark scoring must be checked against the [official scoring implementation](https://github.com/DIUx-xView/xView2_scoring).

Keep image licensing/access terms with your acquisition records. Code availability does not establish permission to redistribute imagery. Reproducible preparation and honest failure reporting are the purpose of this stage; no target accuracy is assumed.


## Current GeoTIFF pilot preprocessing (12 October 2026)

GPU confirmed: RTX 2050, 4096 MiB VRAM; system RAM 16 GB. No model training or inference is enabled.

The loader now accepts PNG and three-channel HWC integer TIFF images. TIFF values outside 0..255 or unexpected layouts are rejected instead of automatically stretched. Decoded copies use uint8 only after validating the range; raw TIFFs and georeferencing remain untouched. Audit metadata retains the source JSON; the raw TIFF remains the authoritative source of geospatial tags.

The pilot's 13 out-of-bounds objects in seven pairs overrun by at most 0.0523001 pixels. For draft preprocessing, an explicit 0.1-pixel tolerance admits these geometries unchanged. Every occurrence is logged in boundary_review.json. Rasterization evaluates only in-image pixel centers. This is a development boundary policy, not a repair, and does not resolve image alignment or approve annotation quality. The default tolerance remains zero; larger than 0.1 is rejected by the CLI.

Commands executed for this pilot (do not repeat into the same output folders):

```powershell
python -m xbdprep audit --raw data/raw/xbd_pilot_v1 --out outputs/geotiff_audit_v1 --boundary-tolerance 0.1
python -m xbdprep select --audit outputs/geotiff_audit_v1 --out outputs/geotiff_selection_v1 --count 40
python -m xbdprep render --selection outputs/geotiff_selection_v1 --out outputs/geotiff_masks_v1
```

Read the render review.csv: individual pairs may still be blocked because overlapping instance pixels or subpixel polygons need review. Never treat an output folder as a training-approved dataset. No examples are silently discarded from the original pilot. The selection/run files carry the tolerance forward to rendering. Four new in-memory tests passed for lossless TIFF conversion, rejection of unsupported ranges/layouts, and unchanged geometry with logged boundary tolerance.


## Overlap policy and alignment diagnostics

Latest findings: [OVERLAP_ALIGNMENT_REPORT.md](outputs/OVERLAP_ALIGNMENT_REPORT.md). `resolve_pilot.py` generated all 40 pairs in `outputs/pilot_resolved_v1` using a building-union mask and explicit ignore masks on overlapping ownership pixels. No polygon ordering wins an ambiguous pixel. `instance_valid` is required to distinguish ambiguity from background; `damage_valid` also masks unclassified severity. Pre-event `damage` is a footprint rendering only, not a damage supervision target. Original polygons remain the reference for future object scoring. No raw image or annotation is modified.

`alignment_audit.py` uses mutual SIFT matches and affine RANSAC with spatial-support heuristics. It saves diagnostic numbers and numbered image sheets, never transforms images. These checks cannot establish ground-truth registration. The initial ORB diagnostic in resolve_pilot is retained separately for traceability. OpenCV is needed for these two scripts; the installed runtime is 4.13.0. Pin a compatible OpenCV/NumPy environment before reproducing elsewhere: the current machine has multiple OpenCV distributions, so it is not a clean reproducibility lock. No dependency installation was performed during these checks.

Commands already executed (use new `--out` paths for reruns):

```powershell
python resolve_pilot.py
python alignment_audit.py
```

The new scripts stop on unexpected data instead of silently excluding pairs. A run without a final `run.json` marked complete is incomplete; do not train from partial outputs. Generated masks are draft supervision, not an approval of alignment or labels. Five new synthetic tests passed, and consistency was verified across all 80 pre/post mask records. Training remains off.

## Landmark review completed

Read [the landmark review](outputs/landmark_review_v1/REVIEW.md) for ten targeted pairs, five contact sheets, and the stadium ground-feature candidate comparison. This assistant review records observations and limitations; it is not independent expert validation. The local template diagnostic uses grayscale normalized correlation, an 81-pixel square template and a 65-pixel search radius. Its scores are not ML accuracy. Candidate coordinates and scores are saved in `stadium_ground_candidates.json`; all remain unverified.

Decision: retain original alignment for the development baseline. Cloud, padding and real terrain changes explain several weak correspondence results; a stadium roof-based global shift is not supported by the local road check. No images or annotations were shifted, no pairs were removed, and no ML ran. Next preparation must inspect valid image coverage and freeze geographic splits before patch generation. The reviewed pilot cannot serve as an independent test set.

## Coverage audit and split proposal (13 October 2026)

[Latest report](outputs/coverage_split_v1/REPORT.md) explains the completed 80-image coverage audit and the full-archive proposed split manifest. `coverage_and_splits.py` verifies pilot image hashes, reads TIFF no-data/geographic metadata, counts black pixels separately, saves diagnostic paired masks, checks pilot bounding-box overlaps, and assigns complete archive pairs by event. It does not train, modify originals, extract more data, detect clouds, or approve the split for training.

```powershell
python -m unittest discover -s tests -p test_coverage_splits.py
python coverage_and_splits.py --out outputs/coverage_split_v2
```

Version v1 already exists; use a new output folder for any rerun. The current proposal reserves all 193 Mexico-earthquake pairs for testing, 545 tier1 Florence/Santa Rosa pairs for validation, and 2,133 remaining eligible tier1 pairs for training. Other data are unused in this protocol. Nine reviewed pilot pairs belong to validation and must not be used for training. Selection uses event identity and original partition, not class counts or model performance.

Eighteen pilot images contain all-zero pixels despite no pixels matching the -99 no-data declaration. The generated nonzero masks are diagnostic candidates, not final usable-area masks. All masks encode 0/1. Read `run.json`: `status: complete` refers to the script; `split_frozen: false` and `training_approved: false` explicitly preserve the pending full-subset geographic, duplicate, annotation and coverage checks. Geographic group IDs must be resolved before patch generation.

## Full selected-subset archive audit

`audit_selected_archive.py` reads the selected train/validation/test members directly from the ordered archive parts. It holds one member at a time, decodes TIFFs, hashes files and decoded pixels, measures zero/no-data coverage, reads label metadata and counts, and checks paired image/label dimensions. It saves reports rather than extracting a second image dataset. Because gzip is sequential, it must read intervening unselected data too; leave the process running until its final summary.

```powershell
python -m unittest discover -s tests -p test_archive_groups.py
python -u audit_selected_archive.py --out outputs/full_subset_audit_v2
```

The initial run uses v1; use a fresh output folder for reruns. `run.json` must say complete. `records.json` contains measured metadata, hashes and label support (including test-label integrity/support information, which must never guide model selection). `screened_splits.csv` groups overlapping/touching or nearby pre/post bounding boxes transitively, also joining exact decoded duplicates. The fixed proximity margin is 0.001 degree around each queried footprint; it is an angular screening rule, not a uniform 100-metre distance. A chain of neighbors can produce a large group, deliberately preserving geographic dependence.

Source groups intersecting the target test are quarantined; training groups intersecting validation are quarantined. Quarantine changes only the manifest, never raw files. Test membership is preserved. The script does not certify polygon validity, cloud-free area, or all near duplicates and does not freeze splits or authorize training. Synthetic tests cover transitive geographic leakage, duplicates at different coordinates, and separated groups.

The v1 run completed successfully. See [the full-subset audit report](outputs/full_subset_audit_v1/REPORT.md). All 11,484 selected members were read; all 5,742 images decoded. There were no exact decoded duplicates and no cross-split conflicts among 493 geographic groups. Counts remain 2,133 train / 545 validation / 193 target test. There are 1,037 images with zero pixels, including 174 with at least 50% zero pixels; no quality exclusions were applied. Full polygon validation and a documented padding/coverage policy remain before the training dataset can be frozen. No ML ran.

## Final preprocessing pipeline

`finish_preprocessing.py` extracts the selected originals into `data/raw/xbd_selected_v1`, verifies every file against the completed audit hashes, validates all pixel polygons, and writes compressed full-image masks under `data/processed/xbd_v1`. Source imagery and annotations are never edited. It does not resize images, generate patches, normalize from test data, or run a model.

```powershell
python -m unittest discover -s tests -p test_final_preprocessing.py
python -u finish_preprocessing.py
python -u validate_processed.py
```

Do not restart extraction while it is running. Existing output directories are refused. For a processing retry after successful extraction, use `--reuse-extracted --out data/processed/xbd_v2`; this verifies the saved originals again and creates a new derived version. An incomplete extraction cannot be reused by this command. Keep original archive parts until the output has been independently verified.

The predeclared rules are saved in `policy.json` before processing. Exact-black regions connected to any image border under 4-connectivity are treated as estimated padding; isolated black regions are retained. No dilation or brightness threshold is used. Both images must have valid coverage at a pixel, and every compared model must use the same joint coverage. This can exclude legitimate border-connected dark pixels and does not identify clouds. No image is excluded just for a large padding fraction. A pair with no jointly valid pixels is quarantined explicitly.

Per-pair NPZ arrays include `joint_valid`, pre/post `building`, `localization_valid`, `instances`, `instance_valid`, `overlap`, and post-event `damage`/`damage_valid`. Masks retain native resolution. Binary masks contain 0/1; instances use uint32 and local IDs mapped to original UIDs in the adjacent JSON. Damage values are 0 background, 1 no damage, 2 minor, 3 major, 4 destroyed, 255 ignore. Always apply the corresponding validity mask; neither instance zero nor a footprint value alone establishes eligible background. No pre-event damage target is created.

All overlapping ownership pixels are ignored for damage/instance supervision but retained in the building union. Unknown severity is ignored for damage, not localization. Polygons with no pixel-center support remain in source vectors and the UID mapping with zero raster pixels. The existing 0.1-pixel boundary tolerance is logged; coordinates are not altered. Invalid annotations quarantine the entire pair rather than being silently repaired. Every target membership remains in the manifest even if quarantined; any reduced evaluable test coverage must be reported explicitly. These masks define an internal curated protocol, not the official benchmark targets.

Successful completion writes a hashed `manifest.csv` with split, geographic group, original paths, eligibility/reason, mask paths and hashes. `run.json` marks the preprocessing and split freeze status. `validate_processed.py` independently checks file hashes, mask consistency, split separation, and target membership, and writes `verification.json`. Its pixel counts describe supervision, not prediction accuracy. Development-only review sheets are deterministic examples, not exhaustive human label certification. Training remains a separate step.

The full v1 preprocessing run and independent verification passed; see [the prepared dataset README](data/processed/xbd_v1/README.md) for results and limitations. Ready counts are 2,096 train / 540 validation / 171 test. The frozen manifest also retains 64 quarantined pairs (37 train / 5 validation / 22 test). In particular, 171 ready test pairs are not the full 193-pair target. Disclose that coverage and the annotation-based exclusions in the paper. `audit_quarantined.py` reproduces the exhaustive issue ledger without repairs. `verification.json` records passed consistency checks and measured supervision counts. No ML ran.
