"""Render a PLNet-12 skeleton sequence to an MP4 (or GIF).

The skeleton is drawn on a plain canvas, or on top of the original video if you have it. The
annotated action span is marked with a coloured bar and the action label.

Examples:
    python skeleton/visualize_skeleton.py --video_id lunge_001 --out lunge_001.mp4
    python skeleton/visualize_skeleton.py --npz data/skeletons/plank/plank_003.npz --out plank.mp4 --crop
    python skeleton/visualize_skeleton.py --video_id pushup_051 --video my_copy.mov --out overlay.mp4
"""

import argparse
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plnet12.constants import KEYPOINT_GROUPS, SKELETON_LINKS  # noqa: E402
from plnet12.data import load_annotations, load_skeleton  # noqa: E402

# BGR colours
COLORS = {"body": (60, 170, 255), "feet": (80, 220, 120), "face": (230, 230, 230),
          "left_hand": (255, 160, 60), "right_hand": (200, 110, 255)}
LEFT_BODY = {(15, 13), (13, 11), (5, 7), (7, 9), (5, 11), (1, 3), (3, 5), (0, 1)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video_id", help="Look up the skeleton and action span in the annotations")
    src.add_argument("--npz", help="Path to a skeleton .npz file")
    p.add_argument("--annotations", default=None)
    p.add_argument("--data_root", default=None, help="Folder that contains skeletons/ (default: ./data)")
    p.add_argument("--out", required=True, help="Output .mp4 or .gif")
    p.add_argument("--video", default=None, help="Optional original video to draw on")
    p.add_argument("--start", type=int, default=None, help="First frame (default: 0)")
    p.add_argument("--end", type=int, default=None, help="Last frame, inclusive (default: last)")
    p.add_argument("--stride", type=int, default=1, help="Render every n-th frame")
    p.add_argument("--max_side", type=int, default=720, help="Long side of the output in pixels")
    p.add_argument("--crop", action="store_true", help="Crop to the region covered by the person")
    p.add_argument("--score_thr", type=float, default=0.3)
    p.add_argument("--no_face", action="store_true", help="Do not draw the 68 face landmarks")
    p.add_argument("--no_overlay_text", action="store_true")
    p.add_argument("--background", default="17,17,17", help="Canvas colour R,G,B when no video is given")
    return p.parse_args()


def crop_box(kpts, scores, w, h, thr, margin=0.12):
    vis = scores > thr
    if not vis.any():
        return 0, 0, w, h
    xs, ys = kpts[..., 0][vis], kpts[..., 1][vis]
    x1, x2 = np.percentile(xs, 0.5), np.percentile(xs, 99.5)
    y1, y2 = np.percentile(ys, 0.5), np.percentile(ys, 99.5)
    mx, my = (x2 - x1) * margin + 10, (y2 - y1) * margin + 10
    return (int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(w, x2 + mx)), int(min(h, y2 + my)))


def draw(canvas, kpts, scores, scale, offset, thr, no_face):
    ox, oy = offset
    pts = (kpts - np.array([ox, oy])) * scale
    th = max(2, int(round(min(canvas.shape[:2]) / 140)))
    for a, b in SKELETON_LINKS:
        if scores[a] < thr or scores[b] < thr:
            continue
        group = next(g for g, idx in KEYPOINT_GROUPS.items() if b in idx)
        color = COLORS[group]
        if group == "body" and (a, b) in LEFT_BODY:
            color = (230, 200, 60)  # left side of the body in cyan, right side in orange
        hand = "hand" in group
        cv2.line(canvas, tuple(np.round(pts[a]).astype(int)), tuple(np.round(pts[b]).astype(int)),
                 color, max(1, th // 2) if hand else th, cv2.LINE_AA)
    for g, idx in KEYPOINT_GROUPS.items():
        if g == "face" and no_face:
            continue
        r = max(1, th // 2) if g in ("face", "left_hand", "right_hand") else th + 1
        for i in idx:
            if scores[i] >= thr:
                cv2.circle(canvas, tuple(np.round(pts[i]).astype(int)), r, COLORS[g], -1, cv2.LINE_AA)


class Writer:
    def __init__(self, path, w, h, fps):
        self.path, self.gif = path, path.lower().endswith(".gif")
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        w, h = w - w % 2, h - h % 2
        self.size = (w, h)
        if shutil.which("ffmpeg"):
            out_args = (["-vf", "split[a][b];[a]palettegen[p];[b][p]paletteuse", "-loop", "0"] if self.gif else
                        ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart"])
            self.proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                 "-r", f"{fps:.3f}", "-i", "-", *out_args, path], stdin=subprocess.PIPE)
            self.cv = None
        else:
            if self.gif:
                raise RuntimeError("GIF output needs ffmpeg")
            self.proc = None
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, frame):
        frame = np.ascontiguousarray(frame[: self.size[1], : self.size[0]])
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv.write(frame)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.cv.release()


def main():
    args = parse_args()
    row = None
    if args.video_id:
        ann = load_annotations(args.annotations)
        row = ann.loc[args.video_id]
        sk = load_skeleton(row, args.data_root)
    else:
        sk = load_skeleton(args.npz)
    kpts, scores, W, H = sk["keypoints"], sk["scores"], sk["width"], sk["height"]
    T = len(kpts)
    start = args.start if args.start is not None else 0
    end = min(args.end if args.end is not None else T - 1, T - 1)
    frames = range(start, end + 1, args.stride)

    x1, y1, x2, y2 = crop_box(kpts[start:end + 1], scores[start:end + 1], W, H, args.score_thr) if args.crop \
        else (0, 0, W, H)
    scale = args.max_side / max(x2 - x1, y2 - y1)
    ow, oh = int(round((x2 - x1) * scale)), int(round((y2 - y1) * scale))
    writer = Writer(args.out, ow, oh, sk["fps"] / args.stride)
    bg = tuple(int(c) for c in args.background.split(","))[::-1]

    cap = None
    if args.video:
        cap = cv2.VideoCapture(args.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    last = start - 1
    for t in frames:
        if cap is not None:
            frame = None
            while last < t:
                ok, frame = cap.read()
                last += 1
                if not ok:
                    frame = None
                    break
            canvas = cv2.resize(frame[y1:y2, x1:x2], (ow, oh)) if frame is not None \
                else np.full((oh, ow, 3), bg, np.uint8)
        else:
            canvas = np.full((oh, ow, 3), bg, np.uint8)
        draw(canvas, kpts[t], scores[t], scale, (x1, y1), args.score_thr, args.no_face)
        if row is not None and not args.no_overlay_text:
            inside = row["start_frame"] <= t <= row["end_frame"]
            bar_h = max(4, oh // 90)
            cv2.rectangle(canvas, (0, oh - bar_h), (ow, oh), (70, 70, 70), -1)
            s = int(ow * row["start_frame"] / max(T - 1, 1))
            e = int(ow * row["end_frame"] / max(T - 1, 1))
            cv2.rectangle(canvas, (s, oh - bar_h), (e, oh), (60, 200, 255), -1)
            cv2.line(canvas, (int(ow * t / max(T - 1, 1)), oh - 3 * bar_h), (int(ow * t / max(T - 1, 1)), oh),
                     (255, 255, 255), 2)
            label = f"{row['action_label']}" + ("" if inside else "  (outside action span)")
            fs = max(0.4, oh / 900)
            cv2.putText(canvas, label, (10, int(30 * fs / 0.8)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (255, 255, 255) if inside else (150, 150, 150), max(1, int(2 * fs)), cv2.LINE_AA)
        writer.write(canvas)
    writer.close()
    if cap is not None:
        cap.release()
    print(f"wrote {args.out} ({len(frames)} frames, {ow}x{oh})")


if __name__ == "__main__":
    main()
