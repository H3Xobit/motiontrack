# MotionTrack

Real-time multi-object tracking pipeline built with PyTorch. Combines **Faster R-CNN** (ResNet-50 + FPN) for object detection with the **SORT** algorithm (Kalman filtering + Hungarian assignment) for persistent identity tracking across video frames.

Trained and evaluated on the [MOT17](https://motchallenge.net/) benchmark with 50 experiment configurations.

![Pipeline Architecture](assets/pipeline_architecture.png)

## How it works

1. **Frame extraction:** Video or image sequence loaded from the MOT17 dataset.
2. **Detection:** Pretrained Faster R-CNN (COCO weights) predicts bounding boxes and confidence scores per frame.
3. **Filtering:** Only detections above a confidence threshold (default 0.8) and belonging to the target class (pedestrians) are kept.
4. **Tracking:** The SORT tracker maintains a Kalman state per object and associates new detections to existing tracks using IoU based Hungarian matching.
5. **Output:** Each detected person receives a persistent ID that carries across frames, producing annotated image sequences or video.

![Detection vs Tracking](assets/detection_vs_tracking.png)

## Experiments

50 experiment runs (`exp1` to `exp50`) exploring different detection thresholds, tracker parameters, and dataset sequences. Experiment logs and results are stored in the [Google Drive folder](https://drive.google.com/drive/folders/1NZq4Jhgw3Qkj2EA6EQKZHd7fOBSMm0lc).

| Parameter | Range tested |
|-----------|-------------|
| Detection confidence threshold | 0.3 to 0.95 |
| Max age (frames before dropping a track) | 1 to 10 |
| Min hits (detections before confirming a track) | 1 to 5 |
| IoU threshold for association | 0.1 to 0.5 |
| Dataset sequences | MOT17 02, 04, 05, 09, 10, 11, 13 |

## Tech stack

| Component | Library |
|-----------|---------|
| Detection model | `torchvision.models.detection.fasterrcnn_resnet50_fpn` (pretrained on COCO) |
| Tracking | [SORT](https://github.com/abewley/sort) (Kalman filter + Hungarian) |
| Framework | PyTorch, torchvision |
| Image processing | OpenCV, Pillow, matplotlib |
| Dataset | [MOT17Det](https://motchallenge.net/) (pedestrian detection/tracking benchmark) |
| Environment | Google Colab (GPU runtime) |

## Project layout

```
motiontrack/
├── notebooks/
│   └── object_detection_and_tracking.ipynb
├── src/
│   ├── detect.py
│   ├── track.py
│   └── utils.py
├── config/
│   └── default.yaml
├── experiments/
│   └── README.md
├── assets/
│   ├── pipeline_architecture.png
│   └── detection_vs_tracking.png
├── requirements.txt
└── README.md
```

## Setup

1. Clone:

   ```bash
   git clone https://github.com/H3Xobit/motiontrack.git
   cd motiontrack
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the notebook in Colab or locally:

   **Colab (recommended):** Open `notebooks/object_detection_and_tracking.ipynb` in [Google Colab](https://colab.research.google.com/) with a GPU runtime.

   **Local:** Requires a CUDA capable GPU and PyTorch with CUDA support.

   ```bash
   jupyter notebook notebooks/object_detection_and_tracking.ipynb
   ```

4. The notebook downloads the MOT17 dataset and SORT repo automatically on first run.

## References

1. Ren et al., "Faster R CNN: Towards Real Time Object Detection with Region Proposal Networks" (NeurIPS 2015)
2. Bewley et al., "Simple Online and Realtime Tracking" (ICIP 2016)
3. [MOT Challenge](https://motchallenge.net/)
4. [SORT implementation](https://github.com/abewley/sort)

## License

Educational and personal use. The MOT17 dataset and SORT code have their own licenses; check their respective repositories.
