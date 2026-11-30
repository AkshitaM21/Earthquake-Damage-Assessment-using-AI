# YOLO damage detection pilot

Completed run: `outputs/yolo_pilot_v3/status.json`. Three epochs on 1,000 training images, followed by validation on 100 images, completed in about 5.90 minutes after weight loading. Final precision 0.05070, recall 0.38983, mAP50 0.08840, mAP50–95 0.03606. These are poor preliminary detection results. The saved CSV confirms exactly three training epochs; the status counter was corrected after the framework's final callback reported a spurious fourth epoch. The original status was retained. Earlier v1/v2 attempts failed before training.

The updated supervisor paper is `outputs/paper_yolo_revision_v1/Mitra_NITCon2027_With_YOLO_Pilot.docx`; all seven rendered pages were inspected. It reports this pilot and the U-Net data flow demonstration without claiming full-project completion.

This experiment implements an additional component of the proposed abstract. It does not establish that the complete CNN/U-Net/YOLO fusion system works.

`prepare_yolo.py` selects 1,000 post-event training images and 100 validation images from the existing frozen event-separated partitions, seed 2026. All target earthquake images remain excluded. Original polygons become normalized axis-aligned boxes with four severity classes. Whole images containing unknown severity are excluded, which changes the evaluation population and must be disclosed. Box envelopes lose polygon detail. Images are saved at original resolution but resized to 640 during training; this can harm small-building detection.

`run_yolo_pilot.py` verifies all exported image and label hashes and split-group separation, downloads official COCO-pretrained YOLO11n weights, and trains for three epochs on the RTX 2050. Settings: batch 2, workers 0, CUDA AMP, AdamW, initial learning rate 0.001, one warmup epoch, seed 2026, mosaic and mixup disabled. The full resolved arguments and package settings are saved by Ultralytics. This differs from the scratch-trained U-Net experiments and is not a controlled model comparison.

The run automatically validates the selected best checkpoint on the same 100 development validation images, with maximum 1,000 detections per image. It records precision, recall, mAP at IoU 0.50 and mAP averaged over IoU 0.50–0.95. These box metrics cannot replace U-Net pixel F1. Validation is used for model selection; it is not an independent earthquake test. Three epochs may be insufficient.

## Files to check

- `outputs/yolo_pilot_v3/status.json`: atomic run status, completed epochs, versions, hashes and final measured metrics. Only `complete` means the run and final validation finished.
- `outputs/yolo_pilot_v3_stderr.log`: detailed output and errors.
- `outputs/yolo_pilot_v3/train/results.csv`: per-epoch losses and validation values.
- `outputs/yolo_pilot_v3/train/weights/best.pt`: selected checkpoint after training.
- `outputs/yolo_pilot_v3/validation`: final validation plots.

Run once with `.\.venv-yolo\Scripts\python.exe -u run_yolo_pilot.py`. The script refuses an existing output directory. Do not launch a duplicate while it is running. The isolated environment inherits existing system packages and is not a fully independent dependency lock.

## Paper reporting

Report only completed, logged experiments. Future performance is unknown; target scores must be explicitly labelled objectives and must never appear as measured results. Do not claim full project completion, YOLO/U-Net fusion, rescue routing or held-out earthquake performance from this pilot. The existing paper predates this run and has not yet been updated with YOLO scores.

Format and training API references: https://docs.ultralytics.com/datasets/detect/ and https://docs.ultralytics.com/modes/train/ .
