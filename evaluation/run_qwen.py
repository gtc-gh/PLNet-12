"""Zero-shot inference of Qwen2-VL / Qwen2.5-VL on PLNet-12 videos (Sect. 3 of the paper).

For every video the model is asked (1) for the action class and its start / end time and (2) one
measurement question chosen by the ground-truth action type. Results are written incrementally to
a prediction CSV that `evaluation/evaluate.py` can score; re-running the command resumes.

The raw PLNet-12 videos are not publicly released (participant privacy). The archived predictions
of every setting in the paper are provided in data/predictions/. This script documents the exact
inference protocol and can be run on your own copy of the videos or on new videos.

Expected video layout: <video_dir>/<action>/<video_id>.mp4 (or <video_dir>/<video_id>.mp4), or pass
--video_list with columns video_id,video_path. In the paper the videos were first re-encoded to
8 fps MP4 (e.g. `ffmpeg -i in.mov -r 8 out.mp4`) and then sampled at --fps by qwen-vl-utils.

Example (Qwen2.5-VL-7B, default setting of Table 3):
    python evaluation/run_qwen.py --model Qwen/Qwen2.5-VL-7B-Instruct --video_dir videos/ \
        --output results/qwen2.5-vl-7b-instruct.csv
"""

import argparse
import csv
import math
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plnet12.constants import ABLATION_ACTIONS, ACTIONS  # noqa: E402
from plnet12.data import load_annotations  # noqa: E402
from plnet12.parsing import parse_number, parse_tad_answer  # noqa: E402
from plnet12.prompts import MEASUREMENT_SCALE, SYSTEM_PROMPT, measurement_prompt, tad_prompt  # noqa: E402

FIELDS = ["video_id", "action", "pred_action", "pred_start_frame", "pred_end_frame", "pred_value",
          "raw_tad_answer", "raw_measurement_answer"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video_dir")
    src.add_argument("--video_list", help="CSV with columns video_id,video_path")
    p.add_argument("--annotations", default=None, help="Default: data/annotations/plnet12.csv")
    p.add_argument("--output", required=True, help="Prediction CSV (resumed if it exists)")
    p.add_argument("--subset", choices=["all", "ablation"], default="all")
    p.add_argument("--prompt", choices=["detailed", "simple"], default="detailed")
    p.add_argument("--fps", type=float, default=2.0, help="Frame sampling rate given to the model")
    p.add_argument("--min_tokens", type=int, default=64, help="min_pixels = min_tokens * 28 * 28")
    p.add_argument("--max_tokens", type=int, default=128, help="max_pixels = max_tokens * 28 * 28")
    p.add_argument("--total_tokens", type=int, default=10240, help="total_pixels = total_tokens * 28 * 28")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--attn_implementation", default="flash_attention_2",
                   help="flash_attention_2 (used in the paper), sdpa or eager")
    p.add_argument("--limit", type=int, default=0, help="Only the first N videos (quick test)")
    return p.parse_args()


def load_model(name, attn):
    from transformers import AutoProcessor

    if "Qwen2.5-VL" in name:
        from transformers import Qwen2_5_VLForConditionalGeneration as Cls
    elif "Qwen2-VL" in name:
        from transformers import Qwen2VLForConditionalGeneration as Cls
    else:
        raise ValueError(f"unsupported model {name}")
    dtype = torch.float16 if "AWQ" in name.upper() else torch.bfloat16  # AWQ checkpoints need autoawq
    model = Cls.from_pretrained(name, torch_dtype=dtype, attn_implementation=attn, device_map="auto")
    return model, AutoProcessor


def video_path_lookup(args):
    if args.video_list:
        with open(args.video_list) as f:
            return {r["video_id"]: r["video_path"] for r in csv.DictReader(f)}

    def find(vid, action):
        for cand in (os.path.join(args.video_dir, action, f"{vid}.mp4"), os.path.join(args.video_dir, f"{vid}.mp4")):
            if os.path.exists(cand):
                return cand
        return None
    return find


class QwenRunner:
    def __init__(self, args):
        self.args = args
        self.model, processor_cls = load_model(args.model, args.attn_implementation)
        self.min_pixels = args.min_tokens * 28 * 28
        self.max_pixels = args.max_tokens * 28 * 28
        self.processor = processor_cls.from_pretrained(args.model, min_pixels=self.min_pixels,
                                                       max_pixels=self.max_pixels)

    @torch.no_grad()
    def chat(self, video_path, text):
        from qwen_vl_utils import process_vision_info

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "video", "video": video_path, "min_pixels": self.min_pixels, "max_pixels": self.max_pixels,
                 "total_pixels": self.args.total_tokens * 28 * 28, "fps": self.args.fps},
                {"type": "text", "text": text},
            ]},
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
        inputs = self.processor(text=[prompt], images=images, videos=videos, padding=True,
                                return_tensors="pt", **video_kwargs).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=self.args.max_new_tokens)  # greedy decoding
        out = out[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def main():
    args = parse_args()
    ann = load_annotations(args.annotations)
    actions = ACTIONS if args.subset == "all" else ABLATION_ACTIONS
    ann = ann[ann["action"].isin(actions)]
    if args.limit:
        ann = ann.head(args.limit)

    done = set()
    if os.path.exists(args.output):
        done = set(pd.read_csv(args.output)["video_id"])
    todo = ann[~ann["video_id"].isin(done)]
    print(f"{len(done)} videos already done, {len(todo)} to go -> {args.output}")
    if todo.empty:
        return

    lookup = video_path_lookup(args)
    runner = QwenRunner(args)
    tad_text = tad_prompt(args.prompt)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    new_file = not os.path.exists(args.output)
    with open(args.output, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, row in enumerate(todo.itertuples(), 1):
            path = lookup(row.video_id, row.action) if callable(lookup) else lookup.get(row.video_id)
            if not path or not os.path.exists(path):
                print(f"[skip] no video for {row.video_id}")
                continue
            raw_tad = runner.chat(path, tad_text)
            action, start, end = parse_tad_answer(raw_tad)
            raw_m = runner.chat(path, measurement_prompt(row.action))
            value = parse_number(raw_m) * MEASUREMENT_SCALE.get(row.action, 1.0)
            writer.writerow(dict(
                video_id=row.video_id, action=row.action, pred_action=action,
                pred_start_frame=start * row.fps if not math.isnan(start) else math.nan,  # seconds -> frames
                pred_end_frame=end * row.fps if not math.isnan(end) else math.nan,
                pred_value=value, raw_tad_answer=raw_tad, raw_measurement_answer=raw_m))
            f.flush()
            print(f"[{i}/{len(todo)}] {row.video_id}: {action!r} {start}-{end}s, value={value}")


if __name__ == "__main__":
    main()
