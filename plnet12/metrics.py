"""Evaluation metrics of PLNet-12 (Sect. 3 of the paper).

Every video contains one ground-truth action instance and the model returns one prediction,
so the TAD "mAP@theta" reported in the paper is the fraction of videos whose prediction has
the correct class *and* a temporal IoU >= theta with the ground-truth span.
"""

import math

import numpy as np

from .constants import IOU_THRESHOLDS


def normalize_label(label):
    """Map a free-form class name (e.g. "Explosive Push Up") to an action key ("explosive_pushup")."""
    if label is None or (isinstance(label, float) and math.isnan(label)):
        return ""
    key = str(label).strip().lower().replace(" ", "_")
    return {"push_up": "pushup", "explosive_push_up": "explosive_pushup"}.get(key, key)


def temporal_iou(gt_start, gt_end, pred_start, pred_end):
    inter = max(0.0, min(gt_end, pred_end) - max(gt_start, pred_start))
    union = max(gt_end, pred_end) - min(gt_start, pred_start)
    return inter / union if union > 0 else 0.0


def tad_scores(gt, pred, thresholds=IOU_THRESHOLDS):
    """TAD scores for one action class.

    gt / pred: aligned lists of dicts with keys action, start_frame, end_frame
    (pred additionally pred_action, pred_start_frame, pred_end_frame).
    Returns {"mAP@0.3": ..., ..., "avg": ...} as fractions in [0, 1].
    """
    hits = {t: 0 for t in thresholds}
    for g, p in zip(gt, pred):
        if normalize_label(p["pred_action"]) != g["action"]:
            continue
        ps, pe = p["pred_start_frame"], p["pred_end_frame"]
        if ps is None or pe is None or math.isnan(ps) or math.isnan(pe):
            continue
        iou = temporal_iou(g["start_frame"], g["end_frame"], ps, pe)
        for t in thresholds:
            hits[t] += iou >= t
    n = max(len(gt), 1)
    res = {f"mAP@{t}": hits[t] / n for t in thresholds}
    res["avg"] = float(np.mean([res[f"mAP@{t}"] for t in thresholds]))
    return res


def mean_absolute_error(values, preds):
    values, preds = np.asarray(values, float), np.asarray(preds, float)
    ok = ~np.isnan(preds)
    return float(np.mean(np.abs(values[ok] - preds[ok]))) if ok.any() else float("nan")


def uniqueness_rate(values):
    """Number of distinct values divided by the number of values (UR in the paper)."""
    values = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    return len(set(values)) / len(values) if values else float("nan")
