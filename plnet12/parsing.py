"""Parsing of the free-form VLM answers."""

import math
import re

_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")
_UNUM = re.compile(r"\d+(?:\.\d+)?")  # times are non-negative


def parse_tad_answer(text):
    """Parse "<action>\\n<start>\\n<end>" into (action, start_sec, end_sec).

    Falls back to "first line = action, first two numbers = start/end" for answers that do not
    follow the template exactly. Missing fields are returned as "" / NaN.
    """
    lines = [l.strip() for l in text.strip().lower().split("\n") if l.strip()]
    if len(lines) == 3:
        try:
            return lines[0], float(lines[1]), float(lines[2])
        except ValueError:
            pass
    if not lines:
        return "", math.nan, math.nan
    # action name = first line up to the first ':' or digit; numbers = everything after it
    head = re.split(r"[:\d]", lines[0], maxsplit=1)[0]
    action = " ".join(re.sub(r"[^a-z ]", " ", head).split())
    rest = (lines[0][len(head):] + " " + " ".join(lines[1:])).replace(" - ", " ")
    nums = [float(x) for x in _UNUM.findall(rest)]
    start = nums[0] if len(nums) > 0 else math.nan
    end = nums[1] if len(nums) > 1 else math.nan
    return action, start, end


def parse_number(text):
    """First number in the answer (NaN if there is none)."""
    m = _NUM.search(text)
    return float(m.group()) if m else math.nan
