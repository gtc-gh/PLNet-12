"""Dataset statistics of PLNet-12 (Table 5 of the paper and a few extra columns).

    python evaluation/dataset_stats.py

Notes on matching Table 5:
* The annotation Uniqueness Rate is computed, as in the paper, over the non-zero measurements
  (17 videos have a measurement of 0); the paper truncates it to two decimals.
* Average lengths are computed from the native videos (num_frames / fps). Table 5 was measured on
  the 8 fps re-encoded copies used for VLM inference, which are about 0.2 s longer.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plnet12.constants import ACTION_LABELS, ACTIONS, MEASUREMENTS  # noqa: E402
from plnet12.data import load_annotations  # noqa: E402
from plnet12.metrics import uniqueness_rate  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", default=None)
    args = p.parse_args()
    ann = load_annotations(args.annotations)

    print(f"{'Action':18s} {'#Videos':>7s} {'Avg len (s)':>11s} {'Avg span (s)':>12s} "
          f"{'Task':>16s} {'Mean value':>12s} {'Annot. UR':>9s}")
    for a in ACTIONS:
        d = ann[ann["action"] == a]
        span = (d["end_frame"] - d["start_frame"]) / d["fps"]
        task, unit = MEASUREMENTS[a]
        ur = uniqueness_rate([v for v in d["value"].tolist() if v != 0])
        print(f"{ACTION_LABELS[a]:18s} {len(d):7d} {d['duration_sec'].mean():11.2f} {span.mean():12.2f} "
              f"{task:>16s} {d['value'].mean():8.2f} {unit:<4s}{ur:9.3f}")
    print(f"{'Total':18s} {len(ann):7d} {ann['duration_sec'].mean():11.2f}   "
          f"({ann['duration_sec'].sum() / 3600:.2f} h of video, {int(ann['num_frames'].sum()):,} frames)")


if __name__ == "__main__":
    main()
