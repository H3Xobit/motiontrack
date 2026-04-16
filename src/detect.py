"""
Detection utilities wrapping torchvision Faster R-CNN.
"""

import torch
import torchvision
from torchvision import transforms as T
from PIL import Image

COCO_NAMES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "N/A",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A", "backpack",
    "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "N/A", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A",
    "N/A", "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "N/A", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

_model = None


def load_model(device="cpu"):
    """Load pretrained Faster R-CNN (ResNet-50 + FPN) once."""
    global _model
    if _model is None:
        _model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
        _model.to(device).eval()
    return _model


def detect(img_path, threshold=0.8, target_label=1, device="cpu"):
    """
    Run detection on a single image.

    Returns list of dicts: [{bbox: [x1,y1,x2,y2], score: float, label: str}]
    """
    model = load_model(device)
    img = Image.open(img_path).convert("RGB")
    tensor = T.ToTensor()(img).to(device)

    with torch.no_grad():
        preds = model([tensor])[0]

    results = []
    for box, label, score in zip(preds["boxes"], preds["labels"], preds["scores"]):
        if score.item() < threshold:
            continue
        if target_label is not None and label.item() != target_label:
            continue
        results.append({
            "bbox": box.cpu().numpy().tolist(),
            "score": round(score.item(), 4),
            "label": COCO_NAMES[label.item()],
        })
    return results
