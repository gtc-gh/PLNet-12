"""Download PLNet-12 from Hugging Face into ./data.

    python scripts/download_data.py                       # everything (annotations, predictions, skeletons)
    python scripts/download_data.py --subset skeletons    # only the skeletons
    python scripts/download_data.py --actions plank lunge # skeletons of selected actions only

The dataset is gated: accept the terms on https://huggingface.co/datasets/gtc-hf/PLNet-12 and log in
with `hf auth login` first.
"""

import argparse
import os

from huggingface_hub import snapshot_download

REPO_ID = "gtc-hf/PLNet-12"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset", choices=["all", "annotations", "predictions", "skeletons"], default="all")
    p.add_argument("--actions", nargs="+", default=None, help="Restrict the skeletons to these actions")
    p.add_argument("--local_dir", default=os.path.join(ROOT, "data"))
    p.add_argument("--revision", default=None)
    args = p.parse_args()

    patterns = ["README.md", "metadata/*"]
    if args.subset in ("all", "annotations"):
        patterns.append("annotations/*")
    if args.subset in ("all", "predictions"):
        patterns.append("predictions/*")
    if args.subset in ("all", "skeletons"):
        patterns += [f"skeletons/{a}/*" for a in args.actions] if args.actions else ["skeletons/**"]

    path = snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=args.local_dir,
                             allow_patterns=patterns, revision=args.revision)
    print(f"Downloaded {REPO_ID} ({args.subset}) to {path}")


if __name__ == "__main__":
    main()
