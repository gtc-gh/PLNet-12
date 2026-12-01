"""Zero-shot prompts used in the paper.

Every video is queried twice: (1) temporal action detection (class + start/end time) and
(2) one measurement question that depends on the action type (distance, duration,
repetition count or displacement).
"""

from .constants import ACTIONS, ACTION_LABELS

SYSTEM_PROMPT = "You are an expert in sports and a helpful assistant."

_INTRO = ("Please watch the video carefully, paying close attention to the sequence of events and action movement. ")

ACTION_DESCRIPTIONS = {
    "arm_span": "The person extends both arms horizontally to measure the full wingspan.",
    "broad_jump": "The person jumps forward from a standing position aiming for maximum horizontal distance.",
    "explosive_pushup": "The person performs a dynamic push-up that propels the body off the ground.",
    "high_knee": "The person runs or marches in place while rapidly lifting knees toward the chest.",
    "lateral_hop": "The person repeatedly hops side-to-side on one or both feet to demonstrate agility.",
    "lunge": "The person steps forward or backward, bending both knees to lower the body in a controlled motion.",
    "plank": "The person maintains a straight-body position, supported by forearms and toes.",
    "pushup": "The person lowers and raises the body using arm strength while keeping the torso straight.",
    "single_leg_stand": "The person balances steadily on one leg for a period of time.",
    "sit_to_reach": "The person sits with legs extended and reaches forward to assess flexibility.",
    "standing_reach": "The person stands upright and stretches one or both arms overhead to measure reach height.",
    "vertical_jump": "The person jumps vertically from a standing position to achieve maximum upward height.",
}


def tad_prompt(prompt_type="detailed"):
    """Temporal action detection prompt.

    prompt_type: "detailed" (class list + one-sentence description per class, the default setting of
    the paper) or "simple" (class list only, the "Prompt ✗" row of Table 4).
    """
    if prompt_type not in ("detailed", "simple"):
        raise ValueError(prompt_type)
    classes = ", ".join(ACTION_LABELS[a] for a in ACTIONS)
    text = (
        _INTRO
        + "Based on your observations, analyze and directly provide only 1 answer using the example output "
          "template for this video without any explanations:\n"
        + f"1) Select the best one action type from the given classes listed ({classes}),\n"
        + "2) Detect the start time of the action (a float number representing the second),\n"
        + "3) Detect the end time of the action (a float number representing the second).\n\n"
    )
    if prompt_type == "detailed":
        text += "Action class descriptions:\n"
        text += "".join(f"- {ACTION_LABELS[a]}: {ACTION_DESCRIPTIONS[a]}\n" for a in ACTIONS)
        text += "\n"
    text += (
        "Output requirements: only 1 action, 1 start time, and 1 end time. No explanation needed. "
        "The response should be plain and concise.\n"
        "Example output format (do not directly copy it, you need to think the answer by yourself based on "
        "the given video):\narm span\n1.23\n4.56"
    )
    return text


def _measurement_header(action):
    return (_INTRO + "Based on your observations, provide the answer using only 1 number for this "
            f"{action} video. No explanations are needed.\n")


def measurement_prompt(action):
    """Measurement question asked for a video of the given (ground-truth) action type."""
    if action in ("arm_span", "standing_reach"):
        return (_measurement_header(action)
                + "What is the maximum reach distance of this participant in meters?\n\n"
                "Measurement Descriptions:\n"
                "Arm Span: maximum distance between left and right fingertips while extending both arms horizontally.\n"
                "Standing Reach: maximum height (from the foot to the fingertip) the participant can reach while "
                "standing upright with one arm extended.\n\n"
                "Example output: 1.8")
    if action in ("plank", "single_leg_stand"):
        return (_measurement_header(action)
                + "How long does this participant hold the position in seconds?\n\n"
                "Measurement Descriptions:\n"
                "Plank: total time the participant holds a stable plank position without breaking form.\n"
                "Single Leg Stand: total time the participant can balance steadily on one leg.\n\n"
                "Example output: 12.3")
    if action in ("high_knee", "lateral_hop", "lunge", "pushup"):
        return (_measurement_header(action)
                + "What is the total number of the repetitions of this participant?\n\n"
                "Measurement Descriptions:\n"
                "High Knee: total number of alternating high knee raises performed.\n"
                "Lateral Hop: total number of side-to-side hops performed over a reference line.\n"
                "Lunge: total number of complete forward lunges performed.\n"
                "Push Up: total number of proper push-ups completed.\n\n"
                "Example output: 20")
    if action in ("broad_jump", "explosive_pushup", "sit_to_reach", "vertical_jump"):
        return (_measurement_header(action)
                + "What is the displacement achieved by the participant in cm?\n\n"
                "Measurement Descriptions:\n"
                "Broad Jump: maximum horizontal distance jumped forward from a standing position.\n"
                "Explosive Push Up: vertical displacement of shoulders from static start position - arms fully "
                "extended - to peak of push-off during an explosive push-up.\n"
                "Sit to Reach: maximum horizontal distance between the tip of the middle finger and the toes while "
                "seated with legs fully extended. A positive value indicates the fingers reached beyond the toes, "
                "while a negative value means the fingers did not reach the toes.\n"
                "Vertical Jump: maximum vertical height reached from a standing jump position.\n\n"
                "Example output: 12.3")
    raise ValueError(f"unknown action {action}")


# The distance question asks for metres; predictions are converted to cm to match the annotations.
MEASUREMENT_SCALE = {"arm_span": 100.0, "standing_reach": 100.0}
