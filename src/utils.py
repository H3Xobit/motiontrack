"""
Visualization and I/O helpers.
"""

import os
import cv2
import numpy as np

# Distinct colors for tracked IDs (BGR for OpenCV)
PALETTE = [
    (0, 255, 255),   # yellow
    (255, 0, 255),   # magenta
    (255, 255, 0),   # cyan
    (0, 255, 0),     # green
    (0, 165, 255),   # orange
    (255, 0, 0),     # blue
    (128, 0, 128),   # purple
    (0, 128, 255),   # gold
]


def color_for_id(track_id):
    """Return a consistent color for a given track ID."""
    return PALETTE[int(track_id) % len(PALETTE)]


def draw_tracks(frame, tracked_objects, thickness=2, font_scale=0.6):
    """
    Draw bounding boxes and ID labels on a frame (in-place).

    Parameters
    ----------
    frame : np.ndarray (BGR)
    tracked_objects : np.ndarray of shape (N, 5) from SORT
    """
    for obj in tracked_objects:
        x1, y1, x2, y2, tid = obj
        color = color_for_id(tid)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        label = f"#{int(tid)}"
        cv2.putText(frame, label, (int(x1) + 4, int(y1) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    return frame


def draw_detections(frame, detections, thickness=2, font_scale=0.5):
    """Draw raw detection boxes with class label and score."""
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        label = f'{det["label"]} {det["score"]:.2f}'
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), thickness)
        cv2.putText(frame, label, (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
    return frame


def load_frame(path):
    """Read an image as BGR numpy array."""
    frame = cv2.imread(path)
    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return frame


def save_frame(path, frame):
    """Write a BGR numpy array to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, frame)


def sorted_image_paths(directory, ext=".jpg"):
    """Return sorted list of image file paths in a directory."""
    names = [f for f in os.listdir(directory) if f.lower().endswith(ext)]
    names.sort()
    return [os.path.join(directory, n) for n in names]
