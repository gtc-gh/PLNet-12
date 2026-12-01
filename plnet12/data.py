"""Loading PLNet-12 annotations, predictions and skeletons."""

import os

import numpy as np
import pandas as pd

DEFAULT_DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_annotations(path=None):
    """Ground-truth annotations as a DataFrame (one row per video, indexed by ``video_id``)."""
    path = path or os.path.join(DEFAULT_DATA_ROOT, "annotations", "plnet12.csv")
    df = pd.read_csv(path)
    return df.set_index("video_id", drop=False)


def load_predictions(path):
    """Prediction CSV with columns video_id, action, pred_action, pred_start_frame, pred_end_frame, pred_value."""
    df = pd.read_csv(path)
    required = {"video_id", "pred_action", "pred_start_frame", "pred_end_frame", "pred_value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    return df.set_index("video_id", drop=False)


def load_skeleton(path_or_row, data_root=None):
    """Load one skeleton file.

    Accepts a path to a ``.npz`` file or an annotation row (uses its ``skeleton`` column).
    Returns a dict with keypoints (T, 133, 2), scores (T, 133), bboxes (T, 5), fps, width, height.
    """
    if not isinstance(path_or_row, (str, os.PathLike)):
        path_or_row = os.path.join(data_root or DEFAULT_DATA_ROOT, path_or_row["skeleton"])
    with np.load(path_or_row) as z:
        return {
            "keypoints": z["keypoints"],
            "scores": z["scores"].astype(np.float32),
            "bboxes": z["bboxes"],
            "fps": float(z["fps"]),
            "width": int(z["width"]),
            "height": int(z["height"]),
        }


def action_segment(skeleton, row):
    """Slice a loaded skeleton to the annotated action span [start_frame, end_frame] of ``row``."""
    s, e = int(row["start_frame"]), int(row["end_frame"]) + 1
    return {k: (v[s:e] if isinstance(v, np.ndarray) else v) for k, v in skeleton.items()}
