<div align="center">

# **PLNet-12: A Vision-Language Benchmark for Zero-Shot Physical Literacy Analysis Across 12 Fundamental Movements**

***Published at AJCAI 2025 (AI 2025: Advances in Artificial Intelligence, LNAI 16371)***

[![Project Page](https://img.shields.io/badge/🌐%20Project-Page-blue)](https://gtc-gh.github.io/PLNet-12/)
[![Paper](https://img.shields.io/badge/📄%20Paper-Springer-b31b1b.svg)](https://doi.org/10.1007/978-981-95-4972-6_19)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Data-ffcc00.svg)](https://huggingface.co/datasets/gtc-hf/PLNet-12)
[![GitHub](https://img.shields.io/badge/💻%20GitHub-Code-green)](https://github.com/gtc-gh/PLNet-12)

</div>

<p align="center">
  <img src="asset/plnet12_pipeline.png" alt="PLNet-12 dataset construction pipeline" width="100%">
</p>

<p align="center">
  <sub><b>Dataset construction pipeline.</b> Pose sequences are extracted from raw videos and processed by a white-box, rule-based algorithm to generate the initial annotations; temporal action boundaries are labelled manually. The annotations are verified against 3D Vicon motion capture and reviewed by a panel of sports professionals.</sub>
</p>

<p align="center">
  <i>PLNet-12 is a video benchmark of 12 fundamental movement skills for physical literacy analysis. Each video is annotated with the temporal span of the movement and a measurement (repetition count, distance, displacement or duration). It evaluates whether vision-language models (VLMs) can localize, recognize and <b>measure</b> everyday movements zero-shot, without task-specific fine-tuning.</i>
</p>

<p align="center">
  ⭐ <b>Please give a star if you find this project helpful or use it in your research!</b>
</p>

---

This is the official repository for the paper **"PLNet-12: A Vision-Language Benchmark for Zero-Shot Physical Literacy Analysis Across 12 Fundamental Movements"** (AJCAI 2025). It contains the unified PLNet-12 annotations, the archived zero-shot predictions of every setting in the paper, the evaluation code, the VLM inference code and the skeleton extraction / visualization tools.

> [!IMPORTANT]
> **The raw videos are not released** to protect the privacy of the participants. Instead, PLNet-12 provides per-frame **2D whole-body skeletons** (133 COCO-WholeBody keypoints from [DWPose](https://github.com/gtc-gh/DWPose-Video-Batch-Inference)) for every video, together with the annotations. All numbers in the paper can be reproduced from the released files.

---

## 📰 News

* **`[2026/12]`**: 🚀 We release the [project page](https://gtc-gh.github.io/PLNet-12/), [code](https://github.com/gtc-gh/PLNet-12) and [data](https://huggingface.co/datasets/gtc-hf/PLNet-12) (annotations, skeletons and archived predictions)!
* **`[2025/11]`**: 🎉 **Our paper is published at AJCAI 2025** ([Springer](https://doi.org/10.1007/978-981-95-4972-6_19)).

---

## 🔍 Key Findings

* **Action Confusion**: VLMs struggle to separate visually similar movements. Lateral Hop is frequently misclassified as High Knee or as unrelated actions (mAP@0.3 of 0.00% for Qwen2.5-VL-7B and 4.55% for Qwen2.5-VL-32B).
* **Fine-Grained Temporal Boundaries**: Short, fast movements whose span is defined by take-off and landing (Broad Jump, Vertical Jump, Explosive Push Up) are localized poorly, exposing a weak joint use of spatial and temporal cues.
* **Temporal Hallucination**: Models output nearly identical measurements for different videos (Uniqueness Rate 0.11 for 7B and 0.19 for 32B, vs. 0.46–1.00 for the human annotations), e.g. repetition counts that are multiples of 5 or 10 regardless of the video.
* **Prompts and Frame Rate Matter**: Adding a one-sentence description of every action raises the average mAP from 21.64% to 26.09%; sampling 8 instead of 2 FPS raises it to 32.20%, a larger gain than doubling the spatial resolution (27.11%).
* **Scale Helps, but Does Not Solve It**: Qwen2.5-VL-32B-AWQ improves the average mAP over the 7B model (44.45% vs. 36.78%), but measurement errors and hallucinated outputs remain.

---

## 📖 The PLNet-12 Benchmark

PLNet-12 contains real-life videos of ordinary participants of different age groups (youth, adults and elderly), recorded indoors and outdoors with hand-held mobile devices. Each video shows one of 12 fundamental movement skills. The benchmark release covers the **659 videos with complete temporal annotations** that are used in all experiments of the paper (Tables 3–5); the paper's Table 1 lists all 701 collected videos.

| Action | #Videos (paper) | #Videos (benchmark) | Avg. length (s) | Measurement | Unit |
|---|:---:|:---:|:---:|---|:---:|
| Arm Span | 41 | 39 | 7.70 | Distance: fingertip to fingertip | cm |
| Broad Jump | 58 | 56 | 7.22 | Displacement: horizontal jump distance | cm |
| Explosive Push Up | 52 | 43 | 15.52 | Displacement: vertical rise of the shoulders | cm |
| High Knee | 56 | 53 | 92.43 | Repetition count | reps |
| Lateral Hop | 44 | 44 | 22.59 | Repetition count | reps |
| Lunge | 60 | 60 | 56.27 | Repetition count | reps |
| Plank | 49 | 41 | 126.95 | Duration of the hold | s |
| Push Up | 82 | 77 | 53.03 | Repetition count | reps |
| Single Leg Stand | 56 | 52 | 51.44 | Duration of the balance | s |
| Sit to Reach | 30 | 30 | 8.07 | Displacement: fingertip beyond the toes (negative if short) | cm |
| Standing Reach | 28 | 28 | 6.31 | Distance: foot to fingertip | cm |
| Vertical Jump | 145 | 136 | 6.67 | Displacement: jump height | cm |
| **Total** | **701** | **659** | | | |

Average lengths are computed from the native videos; Table 5 of the paper measured the 8 FPS re-encoded copies used for VLM inference, which are about 0.2 s longer.

Every video is evaluated on two zero-shot tasks:

1. **Temporal Action Detection (TAD)**: given the untrimmed video and the list of 12 classes, predict the action class and its start and end time.
2. **Measurement**: one regression question that depends on the action type: distance (Arm Span, Standing Reach), displacement (Broad Jump, Explosive Push Up, Sit to Reach, Vertical Jump), repetition count (High Knee, Lateral Hop, Lunge, Push Up) or duration (Plank, Single Leg Stand).

The second-level phase annotations and the physical literacy scores described in the paper are not part of this release.

---

<a id="project-directory-structure"></a>

## 🗂️ Project Directory Structure

```
PLNet-12/
├── asset/
│   └── plnet12_pipeline.png       # README figure (Fig. 1 of the paper)
├── data/
│   ├── README.md                  # Hugging Face dataset card
│   ├── annotations/
│   │   ├── plnet12.csv            # 659 videos: action span + measurement (one row per video)
│   │   └── plnet12.json           # Same content as a list of JSON records
│   ├── predictions/
│   │   ├── settings.json          # Model, FPS, resolution and prompt of every archived setting
│   │   └── <setting>.csv          # Archived zero-shot predictions (Tables 3 and 4)
│   ├── metadata/
│   │   └── keypoints.json         # Names, groups and skeleton links of the 133 keypoints
│   └── skeletons/                 # Downloaded from Hugging Face
│       └── <action>/<video_id>.npz
├── plnet12/                       # Shared library
│   ├── constants.py               # Actions, measurement tasks/units, keypoint layout
│   ├── data.py                    # Annotation, prediction and skeleton loading
│   ├── metrics.py                 # Temporal IoU, TAD mAP, MAE, Uniqueness Rate
│   ├── prompts.py                 # Zero-shot prompts (TAD + measurement questions)
│   └── parsing.py                 # Parsing of the free-form VLM answers
├── evaluation/
│   ├── evaluate.py                # Scores prediction CSVs (Tables 3 and 4)
│   ├── run_qwen.py                # Zero-shot inference with Qwen2-VL / Qwen2.5-VL
│   └── dataset_stats.py           # Dataset statistics (Table 5)
├── skeleton/
│   ├── extract_skeletons.py       # Builds the released skeletons from videos (YOLOX-L + DWPose-L)
│   └── visualize_skeleton.py      # Renders a skeleton sequence to MP4 / GIF
├── scripts/
│   ├── download_data.py           # Downloads the data from Hugging Face
│   └── reproduce_paper.sh         # Reproduces Tables 3, 4 and 5 from the archived predictions
├── requirements.txt               # Evaluation, data loading and visualization
├── requirements-vlm.txt           # Additional dependencies for VLM inference
├── LICENSE                        # Apache License 2.0 (code)
├── NOTICE                         # Copyright notice
└── README.md                      # This README file
```

---

## 🚀 Getting Started

### 1. Installation

```bash
git clone https://github.com/gtc-gh/PLNet-12.git
cd PLNet-12
conda create -n plnet12 python=3.10 -y
conda activate plnet12
pip install -r requirements.txt
```

The annotations and the archived predictions are already included in `data/`, so the evaluation works right after installation. For VLM inference, additionally run `pip install -r requirements-vlm.txt` (tested with PyTorch 2.4, Transformers 4.51, qwen-vl-utils with decord, and flash-attn 2.6).

### 2. Download the Skeletons

The skeletons (659 files, 0.63 GB) are hosted on [Hugging Face](https://huggingface.co/datasets/gtc-hf/PLNet-12). The dataset is gated: request access on the dataset page and log in with `hf auth login` first.

```bash
python scripts/download_data.py                           # annotations, predictions and skeletons
python scripts/download_data.py --subset skeletons        # skeletons only
python scripts/download_data.py --actions plank lunge     # skeletons of selected actions
```

### 3. Data Format

**Annotations** (`data/annotations/plnet12.csv`, one row per video):

| Column | Description |
|---|---|
| `video_id` | Anonymized video identifier, e.g. `lunge_001` |
| `action`, `action_label` | Action key (`lunge`) and class name given to the VLMs (`Lunge`) |
| `fps`, `num_frames`, `width`, `height`, `duration_sec` | Native frame rate, number of frames and frame size of the source video |
| `start_frame`, `end_frame` | Annotated action span (inclusive frame indices at the native frame rate) |
| `start_sec`, `end_sec` | The same span in seconds |
| `task`, `value`, `unit` | Measurement task (`distance`, `displacement`, `repetition_count`, `duration`), ground-truth value and unit |
| `skeleton` | Relative path of the skeleton file |

> [!NOTE]
> Seventeen videos have a measurement of 0 (4 Lateral Hop, 4 Push Up, 9 Single Leg Stand); they are kept in the MAE, as in the paper. For two videos (`arm_span_021`, `single_leg_stand_007`) the annotated `end_frame` lies slightly past the last decoded frame; slicing the skeleton arrays clips it automatically.

**Skeletons** (`data/skeletons/<action>/<video_id>.npz`, one file per video, every frame at the native frame rate, so `start_frame` / `end_frame` index them directly):

| Key | Shape / type | Description |
|---|---|---|
| `keypoints` | `(T, 133, 2)` float32 | x, y in pixels of the source video (0 if no person was detected) |
| `scores` | `(T, 133)` float16 | DWPose keypoint confidence (0 if no person was detected) |
| `bboxes` | `(T, 5)` float32 | x1, y1, x2, y2 and detection score of the tracked person |
| `fps`, `width`, `height` | scalars | Native frame rate and frame size (after the rotation metadata is applied) |

Keypoints follow the COCO-WholeBody order: 0–16 body, 17–22 feet, 23–90 face, 91–111 left hand, 112–132 right hand (`data/metadata/keypoints.json`). Only the largest detected person in each frame is kept.

```python
from plnet12.data import load_annotations, load_skeleton, action_segment

ann = load_annotations()                 # DataFrame indexed by video_id
row = ann.loc["lunge_001"]
sk = load_skeleton(row)                  # dict: keypoints (T,133,2), scores (T,133), bboxes, fps, ...
seg = action_segment(sk, row)            # frames start_frame..end_frame
print(row["value"], row["unit"], seg["keypoints"].shape)
```

To look at a sequence:

```bash
python skeleton/visualize_skeleton.py --video_id lunge_001 --out lunge_001.mp4 --crop
```

---

## 🧪 Evaluation

### 1. Reproducing the Paper

```bash
bash scripts/reproduce_paper.sh
```

This scores the archived predictions in `data/predictions/` and prints Table 3 (Qwen2.5-VL-7B and -32B-AWQ, all 12 actions), Table 4 (prompt / FPS / resolution ablation on 9 actions) and the dataset statistics of Table 5. The archived settings are:

| File (`data/predictions/`) | Model | FPS | Min / max pixels | Prompt | Paper |
|---|---|:---:|:---:|:---:|---|
| `qwen2.5-vl-7b-instruct.csv` | Qwen2.5-VL-7B-Instruct | 2 | 64·28² / 128·28² | detailed | Table 3, Table 4 |
| `qwen2.5-vl-32b-instruct-awq.csv` | Qwen2.5-VL-32B-Instruct-AWQ | 2 | 64·28² / 128·28² | detailed | Table 3 |
| `qwen2.5-vl-7b-instruct_simple-prompt.csv` | Qwen2.5-VL-7B-Instruct | 2 | 64·28² / 128·28² | simple | Table 4 |
| `qwen2.5-vl-7b-instruct_res256.csv` | Qwen2.5-VL-7B-Instruct | 2 | 128·28² / 256·28² | detailed | Table 4 |
| `qwen2.5-vl-7b-instruct_4fps.csv` | Qwen2.5-VL-7B-Instruct | 4 | 64·28² / 128·28² | detailed | Table 4 |
| `qwen2.5-vl-7b-instruct_8fps.csv` | Qwen2.5-VL-7B-Instruct | 8 | 64·28² / 128·28² | detailed | Table 4 |
| `qwen2.5-vl-3b-instruct.csv`, `qwen2-vl-7b-instruct.csv`, `qwen2-vl-2b-instruct.csv` | Qwen2.5-VL-3B, Qwen2-VL-7B, Qwen2-VL-2B | 2 | 64·28² / 128·28² | detailed | additional baselines |

The *detailed* prompt lists the 12 classes with a one-sentence description each; the *simple* prompt lists the class names only (see `plnet12/prompts.py`).

### 2. Evaluating Your Own Predictions

Write one row per video to a CSV with the columns `video_id, pred_action, pred_start_frame, pred_end_frame, pred_value` (frames at the native frame rate, `pred_value` in the unit of the action) and run:

```bash
python evaluation/evaluate.py my_predictions.csv                     # 12 actions (Table 3 layout)
python evaluation/evaluate.py my_predictions.csv --subset ablation   # 9 actions (Table 4 layout)
```

### 3. Zero-Shot Inference with Qwen-VL

`evaluation/run_qwen.py` implements the exact inference protocol of the paper: the model receives the video sampled at `--fps` together with the TAD prompt, and then a second question about the measurement of the ground-truth action type. Results are written incrementally and the script resumes when re-run.

```bash
pip install -r requirements-vlm.txt
python evaluation/run_qwen.py --model Qwen/Qwen2.5-VL-7B-Instruct --video_dir <VIDEO_DIR> \
    --output results/qwen2.5-vl-7b-instruct.csv
# ablations: --prompt simple | --fps 8 | --min_tokens 128 --max_tokens 256
python evaluation/evaluate.py results/qwen2.5-vl-7b-instruct.csv
```

Since the raw videos are not public, this script documents the protocol and can be applied to your own videos (layout `<VIDEO_DIR>/<action>/<video_id>.mp4`). In the paper, the videos were re-encoded to 8 FPS MP4 before being sampled by `qwen-vl-utils`, and all experiments ran on two NVIDIA RTX 4090 GPUs.

> [!NOTE]
> Greedy decoding with bf16 and FlashAttention is not bit-exact across runs, GPUs and library versions, so re-running a setting can change a few predicted boundaries (the measurement answers are usually identical). To reproduce the numbers of the paper, evaluate the archived predictions in `data/predictions/`.

### 4. Skeleton Extraction

The released skeletons were produced with `skeleton/extract_skeletons.py`, which wraps the batched YOLOX-L + DWPose-L pipeline of [DWPose-Video-Batch-Inference](https://github.com/gtc-gh/DWPose-Video-Batch-Inference). Install that repository and its checkpoints (see its README), then run:

```bash
python skeleton/extract_skeletons.py --video_dir <VIDEO_DIR> --out_dir <OUT_DIR> \
    --dwpose_repo <PATH_TO>/DWPose-Video-Batch-Inference
```

---

## 📈 Evaluation Metrics

* **TAD mAP@θ**: Every video contains one ground-truth action instance and the model returns one prediction, so mAP@θ is the fraction of videos whose prediction has the correct class *and* a temporal IoU ≥ θ with the annotated span. We report θ ∈ {0.3, 0.5, 0.7, 0.9} and their mean (Avg.).
* **MAE**: Mean absolute error of the measurement in the unit of the action (cm, repetitions or seconds). Distance answers are requested in metres and converted to cm.
* **Uniqueness Rate (UR)**: Number of distinct predicted measurements divided by the number of videos of an action. A low UR means that the model gives the same answer to different videos, a symptom of temporal hallucination. The UR of the annotations is reported in Table 5 for reference.

The *Average* row averages every column over the actions. In Table 3 of the paper, the per-action *Avg.* column additionally includes θ = 0.1; use `--iou_thresholds 0.1 0.3 0.5 0.7 0.9` to reproduce it.

---

## 📊 Results

**Table 3.** Zero-shot benchmark results (2 FPS, 64·28² to 128·28² pixels per frame, detailed prompt).

| Action | 7B mAP@0.3 | @0.5 | @0.7 | @0.9 | Avg. | MAE | UR | 32B-AWQ mAP@0.3 | @0.5 | @0.7 | @0.9 | Avg. | MAE | UR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm Span | 87.18 | 56.41 | 33.33 | 10.26 | 55.90 | 13.25 | 0.13 | 89.74 | 66.67 | 28.21 | 2.56 | 56.41 | 7.89 | 0.08 |
| Broad Jump | 7.14 | 0.00 | 0.00 | 0.00 | 3.57 | 68.29 | 0.09 | 46.43 | 10.71 | 0.00 | 0.00 | 25.71 | 70.34 | 0.14 |
| Exp Push Up | 13.95 | 11.63 | 0.00 | 0.00 | 7.91 | 13.14 | 0.05 | 58.14 | 41.86 | 18.60 | 6.98 | 40.00 | 9.72 | 0.07 |
| High Knee | 96.23 | 94.34 | 88.68 | 66.04 | 88.68 | 71.19 | 0.13 | 94.34 | 94.34 | 88.68 | 73.58 | 89.06 | 55.51 | 0.36 |
| Lateral Hop | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 12.25 | 0.14 | 4.55 | 4.55 | 4.55 | 0.00 | 3.64 | 16.52 | 0.11 |
| Lunge | 76.67 | 73.33 | 71.67 | 31.67 | 67.67 | 9.08 | 0.13 | 90.00 | 90.00 | 90.00 | 71.67 | 86.33 | 6.90 | 0.13 |
| Plank | 95.12 | 82.93 | 80.49 | 56.10 | 82.93 | 51.72 | 0.27 | 80.49 | 80.49 | 80.49 | 63.41 | 77.07 | 33.67 | 0.46 |
| Push Up | 53.25 | 44.16 | 38.96 | 29.87 | 44.16 | 9.74 | 0.09 | 77.92 | 75.32 | 74.03 | 53.25 | 71.69 | 7.60 | 0.14 |
| Single Leg Stand | 40.38 | 34.62 | 34.62 | 26.92 | 36.54 | 16.65 | 0.17 | 44.23 | 44.23 | 40.38 | 38.46 | 42.31 | 10.88 | 0.44 |
| Sit to Reach | 90.00 | 63.33 | 26.67 | 0.00 | 56.00 | 14.10 | 0.03 | 70.00 | 46.67 | 16.67 | 3.33 | 43.33 | 15.02 | 0.13 |
| Standing Reach | 78.57 | 28.57 | 10.71 | 3.57 | 41.43 | 28.34 | 0.04 | 50.00 | 39.29 | 17.86 | 10.71 | 35.71 | 42.26 | 0.11 |
| Vertical Jump | 14.71 | 7.35 | 4.41 | 1.47 | 9.41 | 25.48 | 0.01 | 30.15 | 13.97 | 5.15 | 0.74 | 19.41 | 13.66 | 0.07 |
| **Average** | **54.43** | **41.39** | **32.46** | **18.82** | **36.78** | - | **0.11** | **61.33** | **50.67** | **38.72** | **27.06** | **44.45** | - | **0.19** |

**Table 4.** Ablation of prompt, frame rate and resolution with Qwen2.5-VL-7B on the 9 actions with short videos (all except High Knee, Plank and Push Up).

| Prompt | FPS | Min pixels | Max pixels | mAP@0.3 | @0.5 | @0.7 | @0.9 | Avg. | UR |
|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|
| ✗ | 2 | 64·28² | 128·28² | 36.95 | 23.73 | 16.56 | 9.33 | 21.64 | 0.08 |
| ✓ | 2 | 64·28² | 128·28² | 45.40 | 30.58 | 20.16 | 8.21 | 26.09 | 0.08 |
| ✓ | 2 | 128·28² | 256·28² | 45.39 | 28.10 | 21.69 | 13.25 | 27.11 | 0.08 |
| ✓ | 4 | 64·28² | 128·28² | 46.00 | 30.42 | 20.02 | 10.19 | 26.66 | 0.09 |
| ✓ | 8 | 64·28² | 128·28² | **53.02** | **36.48** | **26.05** | **13.23** | **32.20** | 0.09 |

---

## 🎓 Citation

If you use PLNet-12 in your research, please cite our AJCAI 2025 paper:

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

---

## 🤝 Acknowledgements

This research is supported by the Advanced Queensland Industry Research Project. We thank all anonymous reviewers and ACs for their constructive suggestions. The skeletons are extracted with [DWPose](https://github.com/IDEA-Research/DWPose) and [YOLOX](https://github.com/open-mmlab/mmdetection) through [MMPose](https://github.com/open-mmlab/mmpose), and the zero-shot experiments use the [Qwen2-VL / Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) models.

---

## 📄 License

* **Code**: released under the [Apache License 2.0](LICENSE). Copyright 2025–2026 Tianchen Guo (see [NOTICE](NOTICE)).
* **Annotations, skeletons and archived predictions**: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for non-commercial research use only.

PLNet-12 shows real people. It must not be used to identify, re-identify or profile individuals, or for surveillance.
