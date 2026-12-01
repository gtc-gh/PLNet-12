"""Evaluate prediction files against the PLNet-12 annotations.

Reports, per action and on average, the TAD scores mAP@{0.3, 0.5, 0.7, 0.9} and their mean,
the MAE of the measurement task (distance / displacement / count / duration) and the
Uniqueness Rate (UR) of the predicted measurements (Table 3 and Table 4 of the paper).

Examples:
    # Table 3 (all 12 actions)
    python evaluation/evaluate.py data/predictions/qwen2.5-vl-7b-instruct.csv
    # Table 4 (ablation subset of 9 actions), several files at once
    python evaluation/evaluate.py data/predictions/qwen2.5-vl-7b-instruct*.csv --subset ablation --summary
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plnet12.constants import ABLATION_ACTIONS, ACTION_LABELS, ACTIONS, IOU_THRESHOLDS  # noqa: E402
from plnet12.data import load_annotations, load_predictions  # noqa: E402
from plnet12.metrics import mean_absolute_error, tad_scores, uniqueness_rate  # noqa: E402


def evaluate(pred_path, annotations, actions, thresholds=IOU_THRESHOLDS):
    pred = load_predictions(pred_path)
    per_action = {}
    for a in actions:
        gt_a = annotations[annotations["action"] == a]
        missing = gt_a.index.difference(pred.index)
        if len(missing) == len(gt_a):
            continue  # this action was not run in this setting
        if len(missing):
            raise ValueError(f"{pred_path}: {len(missing)} {a} videos have no prediction, e.g. {missing[0]}")
        p_a = pred.loc[gt_a.index]
        res = tad_scores(gt_a.to_dict("records"), p_a.to_dict("records"), thresholds)
        res["mae"] = mean_absolute_error(gt_a["value"], p_a["pred_value"])
        res["ur"] = uniqueness_rate(p_a["pred_value"].tolist())
        res["n"] = len(gt_a)
        per_action[a] = res
    keys = [f"mAP@{t}" for t in thresholds] + ["avg", "ur"]
    average = {k: float(np.mean([r[k] for r in per_action.values()])) for k in keys}
    return {"per_action": per_action, "average": average, "actions": list(per_action)}


def format_table(name, result, thresholds=IOU_THRESHOLDS, per_action=True):
    cols = [f"mAP@{t}" for t in thresholds] + ["avg"]
    head = f"{'':18s} " + " ".join(f"{c.replace('mAP@', ''):>7s}" for c in cols) + f" {'MAE':>8s} {'UR':>5s}"
    lines = [f"== {name}", head]
    if per_action:
        for a, r in result["per_action"].items():
            lines.append(f"{ACTION_LABELS[a]:18s} " + " ".join(f"{100 * r[c]:7.2f}" for c in cols)
                         + f" {r['mae']:8.2f} {r['ur']:5.2f}")
    avg = result["average"]
    lines.append(f"{'Average':18s} " + " ".join(f"{100 * avg[c]:7.2f}" for c in cols) + f" {'-':>8s} {avg['ur']:5.2f}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("predictions", nargs="+", help="Prediction CSV file(s)")
    p.add_argument("--annotations", default=None, help="Default: data/annotations/plnet12.csv")
    p.add_argument("--subset", choices=["all", "ablation"], default="all",
                   help="all: 12 actions (Table 3); ablation: the 9 actions of Table 4")
    p.add_argument("--iou_thresholds", type=float, nargs="+", default=list(IOU_THRESHOLDS))
    p.add_argument("--summary", action="store_true", help="Print only the average row of every file")
    p.add_argument("--save_json", default=None, help="Write all metrics to this JSON file")
    args = p.parse_args()

    ann = load_annotations(args.annotations)
    actions = ACTIONS if args.subset == "all" else ABLATION_ACTIONS
    thr = tuple(args.iou_thresholds)
    out = {}
    for path in args.predictions:
        name = os.path.splitext(os.path.basename(path))[0]
        res = evaluate(path, ann, actions, thr)
        if args.subset == "all" and len(res["actions"]) < len(ACTIONS):
            print(f"[note] {name} covers {len(res['actions'])}/12 actions; the average is over those only.")
        print(format_table(name, res, thr, per_action=not args.summary) + "\n")
        out[name] = res
    if args.save_json:
        with open(args.save_json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
