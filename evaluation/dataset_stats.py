"""Dataset statistics of PLNet-12 (Table 5 of the paper and a few extra columns).

    python evaluation/dataset_stats.py
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plnet12.constants import ACTION_LABELS, ACTIONS, MEASUREMENTS  # noqa: E402
from plnet12.data import load_annotations  # noqa: E402
from plnet12.metrics import uniqueness_rate  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", default=None)
    args = p.parse_args()
    ann = load_annotations(args.annotations)

    print(f"{'Action':18s} {'#Videos':>7s} {'Avg len (s)':>11s} {'Avg span (s)':>12s} "
          f"{'Task':>16s} {'Mean value':>11s} {'Annot. UR':>9s}")
    for a in ACTIONS:
        d = ann[ann["action"] == a]
        span = (d["end_frame"] - d["start_frame"]) / d["fps"]
        task, unit = MEASUREMENTS[a]
        print(f"{ACTION_LABELS[a]:18s} {len(d):7d} {d['duration_sec'].mean():11.2f} {span.mean():12.2f} "
              f"{task:>16s} {d['value'].mean():8.2f} {unit:<3s}{uniqueness_rate(d['value'].tolist()):8.2f}")
    print(f"{'Total':18s} {len(ann):7d} {ann['duration_sec'].mean():11.2f}")


if __name__ == "__main__":
    main()
