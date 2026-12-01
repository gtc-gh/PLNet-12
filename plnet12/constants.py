"""Action taxonomy, measurement tasks and keypoint layout of PLNet-12."""

# The 12 fundamental movement skills (first-level categories), in the order used by the paper.
ACTIONS = [
    "arm_span",
    "broad_jump",
    "explosive_pushup",
    "high_knee",
    "lateral_hop",
    "lunge",
    "plank",
    "pushup",
    "single_leg_stand",
    "sit_to_reach",
    "standing_reach",
    "vertical_jump",
]

# Class names as given to the vision-language models (and as printed in the paper tables).
ACTION_LABELS = {
    "arm_span": "Arm Span",
    "broad_jump": "Broad Jump",
    "explosive_pushup": "Explosive Push Up",
    "high_knee": "High Knee",
    "lateral_hop": "Lateral Hop",
    "lunge": "Lunge",
    "plank": "Plank",
    "pushup": "Push Up",
    "single_leg_stand": "Single Leg Stand",
    "sit_to_reach": "Sit to Reach",
    "standing_reach": "Standing Reach",
    "vertical_jump": "Vertical Jump",
}

# Additional (measurement) annotation of every action: (task, unit).
MEASUREMENTS = {
    "arm_span": ("distance", "cm"),
    "standing_reach": ("distance", "cm"),
    "broad_jump": ("displacement", "cm"),
    "explosive_pushup": ("displacement", "cm"),
    "sit_to_reach": ("displacement", "cm"),
    "vertical_jump": ("displacement", "cm"),
    "high_knee": ("repetition_count", "reps"),
    "lateral_hop": ("repetition_count", "reps"),
    "lunge": ("repetition_count", "reps"),
    "pushup": ("repetition_count", "reps"),
    "plank": ("duration", "s"),
    "single_leg_stand": ("duration", "s"),
}

TASKS = ["distance", "displacement", "repetition_count", "duration"]

# The ablation study (Table 4 of the paper) is run on the 9 actions with short videos;
# High Knee, Plank and Push Up (the three longest classes) are left out.
ABLATION_ACTIONS = [a for a in ACTIONS if a not in ("high_knee", "plank", "pushup")]

# IoU thresholds reported in the paper.
IOU_THRESHOLDS = (0.3, 0.5, 0.7, 0.9)

# ---------------------------------------------------------------------------------------
# COCO-WholeBody keypoints (133) as predicted by DWPose:
#   0-16 body, 17-22 feet, 23-90 face (68), 91-111 left hand (21), 112-132 right hand (21)
# ---------------------------------------------------------------------------------------
_BODY = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]
_FEET = ["left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe", "right_heel"]
_FACE = [f"face_{i}" for i in range(68)]
_HAND = ["root"] + [f"{finger}_{j}" for finger in ("thumb", "forefinger", "middle_finger", "ring_finger", "pinky_finger")
                    for j in range(1, 5)]
KEYPOINT_NAMES = _BODY + _FEET + _FACE + [f"left_hand_{n}" for n in _HAND] + [f"right_hand_{n}" for n in _HAND]
assert len(KEYPOINT_NAMES) == 133

KEYPOINT_GROUPS = {
    "body": list(range(0, 17)),
    "feet": list(range(17, 23)),
    "face": list(range(23, 91)),
    "left_hand": list(range(91, 112)),
    "right_hand": list(range(112, 133)),
}

_BODY_LINKS = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
               (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
_FEET_LINKS = [(15, 17), (15, 18), (15, 19), (16, 20), (16, 21), (16, 22)]
_HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11),
               (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
SKELETON_LINKS = (_BODY_LINKS + _FEET_LINKS
                  + [(9, 91), (10, 112)]  # wrists to hand roots
                  + [(a + 91, b + 91) for a, b in _HAND_LINKS]
                  + [(a + 112, b + 112) for a, b in _HAND_LINKS])
