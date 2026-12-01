---
license: cc-by-nc-4.0
language:
  - en
pretty_name: PLNet-12
size_categories:
  - n<1K
task_categories:
  - video-classification
tags:
  - physical-literacy
  - fundamental-movement-skills
  - temporal-action-detection
  - repetition-counting
  - skeleton
  - pose-estimation
  - human-motion
  - sports
  - vision-language-models
  - zero-shot
  - benchmark
configs:
  - config_name: annotations
    default: true
    data_files:
      - split: test
        path: annotations/plnet12.csv
# The fields below only take effect if "Access requests" (gated access) is enabled in the dataset settings.
extra_gated_prompt: >-
  PLNet-12 is released for non-commercial research only. The skeletons are derived from videos of real
  participants. By requesting access, you agree to use PLNet-12 only for non-commercial research and not to
  use it to identify, re-identify or profile individuals, or for surveillance.
extra_gated_fields:
  Name: text
  Affiliation: text
  I agree to use this dataset for non-commercial research only: checkbox
  I will not use this dataset to identify or re-identify individuals, or for surveillance: checkbox
---

# PLNet-12

**PLNet-12: A Vision-Language Benchmark for Zero-Shot Physical Literacy Analysis Across 12 Fundamental Movements** (AJCAI 2025)

[🌐 Project Page](https://gtc-gh.github.io/PLNet-12/) · [💻 Code](https://github.com/gtc-gh/PLNet-12) · [📄 Paper](https://doi.org/10.1007/978-981-95-4972-6_19)

![PLNet-12 dataset construction pipeline](https://huggingface.co/datasets/gtc-hf/PLNet-12/resolve/main/assets/pipeline.png)

PLNet-12 is a video benchmark of **12 fundamental movement skills** (Arm Span, Broad Jump, Explosive Push Up, High Knee, Lateral Hop, Lunge, Plank, Push Up, Single Leg Stand, Sit to Reach, Standing Reach, Vertical Jump) for physical literacy analysis. The videos show ordinary participants of different age groups, recorded indoors and outdoors with hand-held mobile devices. Every video is annotated with

- the **temporal span** of the movement (start and end frame), for zero-shot temporal action detection, and
- a **measurement**: repetition count, distance, displacement or duration, depending on the movement.

The annotations come from a semi-automated, rule-based pipeline with manually labelled temporal boundaries, verified against 3D Vicon motion capture and reviewed by sports professionals.

> **The raw videos are not released** to protect the privacy of the participants. This repository provides the unified annotations, per-frame **2D whole-body skeletons** of every video and the archived zero-shot predictions of every setting in the paper. The code is on [GitHub](https://github.com/gtc-gh/PLNet-12).

## Dataset at a Glance

| Action | #Videos | Avg. length (s) | Measurement | Unit |
|---|:---:|:---:|---|:---:|
| Arm Span | 39 | 7.70 | Distance: fingertip to fingertip | cm |
| Broad Jump | 56 | 7.22 | Displacement: horizontal jump distance | cm |
| Explosive Push Up | 43 | 15.52 | Displacement: vertical rise of the shoulders | cm |
| High Knee | 53 | 92.43 | Repetition count | reps |
| Lateral Hop | 44 | 22.59 | Repetition count | reps |
| Lunge | 60 | 56.27 | Repetition count | reps |
| Plank | 41 | 126.95 | Duration of the hold | s |
| Push Up | 77 | 53.03 | Repetition count | reps |
| Single Leg Stand | 52 | 51.44 | Duration of the balance | s |
| Sit to Reach | 30 | 8.07 | Displacement: fingertip beyond the toes (negative if short) | cm |
| Standing Reach | 28 | 6.31 | Distance: foot to fingertip | cm |
| Vertical Jump | 136 | 6.67 | Displacement: jump height | cm |
| **Total** | **659** | | | |

Average lengths are computed from the native videos; Table 5 of the paper measured the 8 FPS re-encoded copies used for VLM inference, which are about 0.2 s longer. These are the 659 videos with complete temporal annotations used in all experiments of the paper (the paper's Table 1 lists all 701 collected videos). PLNet-12 is an evaluation-only (zero-shot) benchmark, so all videos belong to the `test` split. The second-level phase annotations and the physical literacy scores described in the paper are not part of this release.

## Repository Structure

```
annotations/
  plnet12.csv              # one row per video (also shown in the Dataset Viewer)
  plnet12.json             # the same records as JSON
skeletons/
  <action>/<video_id>.npz  # 659 files, one per video
predictions/
  settings.json            # model, FPS, resolution and prompt of every setting
  <setting>.csv            # archived zero-shot predictions (Tables 3 and 4 of the paper)
metadata/
  keypoints.json           # names, groups and skeleton links of the 133 keypoints
```

### Annotations

| Column | Description |
|---|---|
| `video_id` | Anonymized video identifier, e.g. `lunge_001` |
| `action`, `action_label` | Action key (`lunge`) and class name given to the VLMs (`Lunge`) |
| `fps`, `num_frames`, `width`, `height`, `duration_sec` | Native frame rate, number of frames and frame size of the source video |
| `start_frame`, `end_frame` | Annotated action span (inclusive frame indices at the native frame rate) |
| `start_sec`, `end_sec` | The same span in seconds |
| `task`, `value`, `unit` | Measurement task (`distance`, `displacement`, `repetition_count`, `duration`), ground-truth value and unit |
| `skeleton` | Relative path of the skeleton file |

> **Note.** Seventeen videos have a measurement of 0 (4 Lateral Hop, 4 Push Up, 9 Single Leg Stand); they are kept in the MAE, as in the paper. For two videos (`arm_span_021`, `single_leg_stand_007`) the annotated `end_frame` lies slightly past the last decoded frame; slicing the skeleton arrays clips it automatically.

### Skeletons

Every frame of every video is processed at its native frame rate, so `start_frame` and `end_frame` index the skeleton arrays directly. Each `.npz` file contains:

| Key | Shape / type | Description |
|---|---|---|
| `keypoints` | `(T, 133, 2)` float32 | x, y in pixels of the source video (0 if no person was detected) |
| `scores` | `(T, 133)` float16 | DWPose keypoint confidence (0 if no person was detected) |
| `bboxes` | `(T, 5)` float32 | x1, y1, x2, y2 and detection score of the person |
| `fps`, `width`, `height` | scalars | Native frame rate and frame size (after the rotation metadata is applied) |

The keypoints follow the **COCO-WholeBody** layout (0–16 body, 17–22 feet, 23–90 face, 91–111 left hand, 112–132 right hand) and were estimated with **DWPose-L** (`dw-ll_ucoco_384`) on top of a **YOLOX-L** person detector, using [DWPose-Video-Batch-Inference](https://github.com/gtc-gh/DWPose-Video-Batch-Inference). Only the largest detected person in each frame is kept. The skeletons are raw per-frame estimates without temporal smoothing.

### Predictions

Each prediction CSV has the columns `video_id, action, pred_action, pred_start_frame, pred_end_frame, pred_value`, with frames at the native frame rate and `pred_value` in the unit of the action. `settings.json` describes the setting of each file (Qwen2.5-VL-7B / 32B-AWQ in Table 3; prompt, FPS and resolution ablations in Table 4; Qwen2.5-VL-3B and Qwen2-VL-2B / 7B as additional baselines).

## How to Use

This dataset is gated: accept the terms on this page and log in with `hf auth login` before downloading.

```bash
git clone https://github.com/gtc-gh/PLNet-12.git
cd PLNet-12
pip install -r requirements.txt

hf auth login
python scripts/download_data.py     # annotations, predictions and skeletons into ./data
bash scripts/reproduce_paper.sh     # Tables 3, 4 and 5 of the paper
```

Or load the files directly:

```python
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

ann = pd.read_csv(hf_hub_download("gtc-hf/PLNet-12", "annotations/plnet12.csv", repo_type="dataset"))
row = ann[ann.video_id == "lunge_001"].iloc[0]
sk = np.load(hf_hub_download("gtc-hf/PLNet-12", row.skeleton, repo_type="dataset"))
kpts = sk["keypoints"][row.start_frame:row.end_frame + 1]   # (frames, 133, 2) inside the action span
print(row.action_label, row.value, row.unit, kpts.shape)
```

## Citation

```bibtex
@inproceedings{guo2025plnet,
  title     = {{PLNet-12}: A Vision-Language Benchmark for Zero-Shot Physical Literacy Analysis Across 12 Fundamental Movements},
  author    = {Guo, Tianchen and Logan, Peter Anthony and Wackwitz, Thomas and Martin, David},
  booktitle = {Australasian Joint Conference on Artificial Intelligence},
  series    = {Lecture Notes in Computer Science},
  volume    = {16371},
  pages     = {242--254},
  year      = {2025},
  publisher = {Springer},
  doi       = {10.1007/978-981-95-4972-6_19}
}
```

## License

The annotations, skeletons and archived predictions are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for non-commercial research use only. PLNet-12 must not be used to identify, re-identify or profile individuals, or for surveillance. The code is released under the Apache License 2.0 on [GitHub](https://github.com/gtc-gh/PLNet-12).
