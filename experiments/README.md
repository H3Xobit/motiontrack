# Experiments

50 experiment runs (`exp1` to `exp50`) varying detection thresholds, SORT hyperparameters, and MOT17 sequences.

Full results (annotated frames, metrics, logs) are stored on Google Drive:

**[Experiment results (Google Drive)](https://drive.google.com/drive/folders/1NZq4Jhgw3Qkj2EA6EQKZHd7fOBSMm0lc)**

Each `expN/` folder contains:
- Annotated output frames with tracking IDs
- Detection JSON (per frame bounding boxes and scores)
- Configuration snapshot (threshold, max_age, min_hits, iou)
- Evaluation metrics where applicable
