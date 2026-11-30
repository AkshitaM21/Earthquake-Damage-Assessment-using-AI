# Longer YOLO run and fixed fusion comparison

The authorized workflow is running locally. Do not start another copy.

1. `run_yolo_extended.py`: trains YOLO11n from the same initial COCO weights for 20 epochs on the frozen 1,000-image training set. The same 100 development validation images select the checkpoint. Original three-epoch results remain unchanged. Epoch count and patience change; consequently the learning-rate decay schedule is longer. This is a new run, not checkpoint continuation.
2. `evaluate_fusion.py`: after training completes, compares detector-only outputs with a predeclared heuristic combination on all 100 validation images. It reads ground-truth detection labels only after producing predictions. The saved paired U-Net supplies full-resolution localization and severity. Mean localization inside a covered box must reach 0.5. An equal blend combines localization-weighted U-Net severity with a top-score/uniform-remainder YOLO proxy. This proxy is not a calibrated probability distribution. Box scores are multiplied by the winning blended value. The rule is exploratory, not optimized against test data.
3. Both methods use the same candidate threshold 0.001, NMS IoU 0.7, maximum 1,000 detections and one-to-one IoU matching. AP uses Ultralytics integration. Per-class operating-point metrics use score 0.25 and IoU 0.5; these must not be confused with optimal-threshold library precision/recall. Scores in this shared evaluator may differ from the separate library validation pass because preprocessing/batching paths differ. Compare methods within the same evaluator.
4. Three seed-selected examples receive box overlays and spatial fused label maps. The map includes U-Net-positive pixels within retained detector boxes; highest-score retained boxes resolve overlaps. No rescue routing or infrastructure safety decision is implemented.
5. `finish_extended_workflow.py`: waits for training, invokes evaluation and builds a separate paper draft with only completed results. It fails explicitly if training fails or exceeds its two-hour waiting limit. It does not email or submit anything.
6. `update_paper_extended.py`: uses measured reports to update the earlier Word paper. The revised draft requires a final rendered-page inspection before delivery.

## Status and evidence

- `outputs/yolo_extended_v1/status.json`: training progress and standalone validation.
- `outputs/yolo_extended_v1/train/results.csv`: per-epoch evidence.
- `outputs/extended_workflow_status.json`: current downstream workflow stage.
- `outputs/fusion_evaluation_v1/report.json`: created when fusion evaluation starts; only `complete` confirms all 100 images finished.
- `outputs/paper_extended_revision_v1/Mitra_NITCon2027_Extended_Experiments.docx`: created only after both experiments complete, initially pending visual review.

Tests in `tests/test_fusion_rules.py` passed for one-to-one matching of duplicates, wrong classes, empty targets, unavailable coverage and a supported class prediction. These verify specific code contracts, not research accuracy. Training box counts are 25,975 no damage, 3,928 minor, 5,583 major and 4,782 destroyed; validation counts are 2,075, 42, 219 and 671. The conversion recorded 375 rejected candidate images containing unknown severity, across both selection pools before reaching the requested counts. No labels were rebalanced or altered to improve scores. A visual check of the saved training mosaic found no obvious box-coordinate scaling error; this is not expert certification of the annotations.

The earthquake target remains untouched. All reported comparisons use development validation and must be described as preliminary. Fusion may perform worse than YOLO alone, especially because the saved U-Net has poor severity performance. Failed or worse results remain in the report and paper.
