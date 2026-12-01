"""Extract per-frame 2D whole-body skeletons (COCO-WholeBody, 133 keypoints) from videos.

This is the script used to build the released PLNet-12 skeletons. It wraps the batched
YOLOX-L + DWPose-L pipeline of DWPose-Video-Batch-Inference
(https://github.com/gtc-gh/DWPose-Video-Batch-Inference), but

* streams the video in chunks instead of loading it fully into memory,
* keeps every frame at the native frame rate (frame index i in the output == frame i of
  the video, so the temporal annotations ``start_frame`` / ``end_frame`` index it directly),
* returns keypoints in the original pixel coordinates of the (orientation-corrected) video,
* keeps the raw COCO-WholeBody keypoint order (no OpenPose re-ordering, no extra neck joint).

Only the largest detected person in each frame is kept (same rule as the original tool).

Output: one ``<video_id>.npz`` per video with

    keypoints  float32 (T, 133, 2)   x, y in pixels (0 where no person was detected)
    scores     float16 (T, 133)      DWPose keypoint confidence (0 where no person was detected)
    bboxes     float32 (T, 5)        x1, y1, x2, y2, detection score of the selected person
    fps        float32 ()            native frame rate
    width      int32   ()            frame width in pixels (after rotation metadata is applied)
    height     int32   ()            frame height in pixels

Usage:
    python skeleton/extract_skeletons.py \
        --video_list videos.csv            # columns: video_id,video_path
        --out_dir data/skeletons \
        --dwpose_repo /path/to/DWPose-Video-Batch-Inference

    # or simply a folder of videos (the file stem becomes the video_id)
    python skeleton/extract_skeletons.py --video_dir my_videos/ --out_dir out/ --dwpose_repo ...
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

NUM_KPTS = 133
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video_list", type=str, help="CSV with columns video_id,video_path")
    src.add_argument("--video_dir", type=str, help="Folder of videos (searched recursively)")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--dwpose_repo", type=str, required=True,
                   help="Path to a clone of DWPose-Video-Batch-Inference with the two checkpoints in place")
    p.add_argument("--det_ckpt", type=str, default=None, help="Override the YOLOX-L checkpoint path")
    p.add_argument("--pose_ckpt", type=str, default=None, help="Override the DWPose-L checkpoint path")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--chunk", type=int, default=256, help="Frames decoded per chunk")
    p.add_argument("--det_batch", type=int, default=64, help="YOLOX batch size")
    p.add_argument("--pose_batch", type=int, default=128, help="DWPose batch size")
    p.add_argument("--max_side", type=int, default=1920,
                   help="Frames whose long side exceeds this are downscaled for inference "
                        "(keypoints are mapped back to the original resolution)")
    p.add_argument("--bbox_thr", type=float, default=0.3)
    p.add_argument("--shard", type=str, default="0/1", help="i/n: process every n-th video starting at i")
    p.add_argument("--threads", type=int, default=0,
                   help="CPU threads per process for PyTorch/OpenCV (0 = library default); set this when "
                        "running several processes in parallel")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def list_videos(args):
    if args.video_list:
        with open(args.video_list) as f:
            items = [(r["video_id"], r["video_path"]) for r in csv.DictReader(f)]
    else:
        items = sorted((p.stem, str(p)) for p in Path(args.video_dir).rglob("*")
                       if p.suffix.lower() in VIDEO_EXTS)
    i, n = map(int, args.shard.split("/"))
    return items[i::n]


class SkeletonExtractor:
    def __init__(self, args):
        repo = Path(args.dwpose_repo).resolve()
        sys.path.insert(0, str(repo))
        # Batched inference helpers of DWPose-Video-Batch-Inference
        from DWPose_usage.inference_detector import inference_detector
        from DWPose_usage.inference_topdown import inference_topdown
        from mmdet.apis import init_detector
        from mmpose.apis import init_model
        from mmpose.utils import adapt_mmdet_pipeline

        self._inference_detector = inference_detector
        self._inference_topdown = inference_topdown

        det_cfg = repo / "DWPose_usage/yolox_config/yolox_l_8xb8-300e_coco.py"
        pose_cfg = repo / "DWPose_usage/dwpose_config/dwpose-l_384x288.py"
        det_ckpt = args.det_ckpt or repo / "DWPose_usage/yolox_config/yolox_l_8x8_300e_coco_20211126_140236-d3bd2b23.pth"
        pose_ckpt = args.pose_ckpt or repo / "DWPose_usage/dwpose_config/dw-ll_ucoco_384.pth"

        self.detector = init_detector(str(det_cfg), str(det_ckpt), device=args.device)
        self.detector.cfg = adapt_mmdet_pipeline(self.detector.cfg)
        self.pose_estimator = init_model(str(pose_cfg), str(pose_ckpt), device=args.device)
        self.args = args

    @torch.no_grad()
    def detect(self, frames):
        """Largest person box per frame: (N, 5) [x1, y1, x2, y2, score]; score 0 = no person."""
        from mmpose.evaluation.functional import nms

        out = np.zeros((len(frames), 5), dtype=np.float32)
        for s in range(0, len(frames), self.args.det_batch):
            results = self._inference_detector(self.detector, frames[s:s + self.args.det_batch])
            for j, res in enumerate(results):
                inst = res.pred_instances.cpu().numpy()
                boxes = np.concatenate([inst.bboxes, inst.scores[:, None]], axis=1)
                boxes = boxes[np.logical_and(inst.labels == 0, inst.scores > self.args.bbox_thr)]
                if len(boxes) == 0:
                    continue
                boxes = boxes[nms(boxes, self.args.bbox_thr)]
                areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                out[s + j] = boxes[int(np.argmax(areas))]
        return out

    @torch.no_grad()
    def estimate(self, frames, boxes):
        """Keypoints (N, 133, 2) and scores (N, 133) for frames that have a box."""
        kpts = np.zeros((len(frames), NUM_KPTS, 2), dtype=np.float32)
        scores = np.zeros((len(frames), NUM_KPTS), dtype=np.float32)
        valid = np.where(boxes[:, 4] > 0)[0]
        for s in range(0, len(valid), self.args.pose_batch):
            idx = valid[s:s + self.args.pose_batch]
            results = self._inference_topdown(self.pose_estimator, [frames[i] for i in idx],
                                              boxes[idx, :4][:, None, :])
            for i, res in zip(idx, results):
                pred = res.pred_instances
                kpts[i] = pred.keypoints[0]
                scores[i] = pred.keypoint_scores[0]
        return kpts, scores

    def process_video(self, path):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        all_k, all_s, all_b = [], [], []
        width = height = None
        scale = 1.0
        while True:
            frames = []
            for _ in range(self.args.chunk):
                ok, frame = cap.read()  # OpenCV applies the rotation metadata by default
                if not ok:
                    break
                if width is None:
                    height, width = frame.shape[:2]
                    scale = min(1.0, self.args.max_side / max(height, width))
                if scale < 1.0:
                    frame = cv2.resize(frame, (round(width * scale), round(height * scale)),
                                       interpolation=cv2.INTER_AREA)
                frames.append(frame)
            if not frames:
                break
            boxes = self.detect(frames)
            kpts, scores = self.estimate(frames, boxes)
            if scale < 1.0:
                kpts /= scale
                boxes[:, :4] /= scale
            all_k.append(kpts)
            all_s.append(scores)
            all_b.append(boxes)
        cap.release()
        if not all_k:
            raise RuntimeError(f"no frames decoded from {path}")
        return dict(keypoints=np.concatenate(all_k).astype(np.float32),
                    scores=np.concatenate(all_s).astype(np.float16),
                    bboxes=np.concatenate(all_b).astype(np.float32),
                    fps=np.float32(fps), width=np.int32(width), height=np.int32(height))


def main():
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
        cv2.setNumThreads(args.threads)
    os.makedirs(args.out_dir, exist_ok=True)
    videos = list_videos(args)
    extractor = SkeletonExtractor(args)
    print(f"[{args.shard}] {len(videos)} videos -> {args.out_dir}", flush=True)
    for k, (vid, path) in enumerate(videos, 1):
        out_path = os.path.join(args.out_dir, f"{vid}.npz")
        if os.path.exists(out_path) and not args.overwrite:
            continue
        t0 = time.time()
        res = extractor.process_video(path)
        tmp = out_path + ".tmp.npz"
        np.savez_compressed(tmp, **res)
        os.replace(tmp, out_path)
        T = len(res["keypoints"])
        det_rate = float((res["bboxes"][:, 4] > 0).mean())
        dt = time.time() - t0
        print(f"[{args.shard}] {k}/{len(videos)} {vid}: {T} frames, person in {det_rate:.1%}, "
              f"{T / dt:.1f} fps", flush=True)


if __name__ == "__main__":
    main()
