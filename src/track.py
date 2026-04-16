"""
SORT-based multi-object tracker wrapper.

Requires the `sort` package (https://github.com/abewley/sort).
Clone it into this repo or install via the notebook setup cell.
"""

import numpy as np

try:
    from sort import Sort
except ImportError:
    Sort = None


def create_tracker(max_age=1, min_hits=3, iou_threshold=0.3):
    """Instantiate a SORT tracker with given hyperparameters."""
    if Sort is None:
        raise ImportError(
            "SORT not found. Clone https://github.com/abewley/sort into the project root "
            "or add it to sys.path before importing."
        )
    return Sort(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)


def update_tracker(tracker, detections):
    """
    Feed detections into the tracker and return tracked objects.

    Parameters
    ----------
    tracker : Sort instance
    detections : list of dicts with 'bbox' [x1,y1,x2,y2] and 'score'

    Returns
    -------
    np.ndarray of shape (N, 5): [x1, y1, x2, y2, track_id]
    """
    if not detections:
        return tracker.update(np.empty((0, 5)))

    arr = np.array([d["bbox"] + [d["score"]] for d in detections])
    return tracker.update(arr)
