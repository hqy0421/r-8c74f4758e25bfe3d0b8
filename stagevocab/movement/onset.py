"""Detect which wrist leaves its rest position first.

The detector works on shoulder-normalised body-relative coordinates, so the
decision is independent of image scale. Ordering compares the time gap between
the two onset frames against the clip's own median frame interval, which keeps
the conclusion stable when the whole segment is played faster or slower.
"""

from statistics import median

from stagevocab.movement.motion import JOINTS, body_points

# A wrist counts as moving once it is this far (in shoulder widths) from its
# rest position. Spatial and scale-free, so timestamp rescaling cannot change it.
ONSET_THRESHOLD = 0.08
# The displacement must stay above the threshold for this many consecutive
# frames so a single jittery frame cannot masquerade as a leading wrist.
ONSET_HOLD = 2
# Two onsets closer than this fraction of the median frame interval are treated
# as simultaneous. Relative timing keeps this robust to whole-clip tempo changes.
SIMULTANEOUS_TOLERANCE = 0.6

WRISTS = (("left_wrist", "left", "左腕"), ("right_wrist", "right", "右腕"))
SIDES = {"left": "左腕", "right": "右腕"}


def _rest_position(series):
    # The first frames hold the preparation pose; average them for a stable rest.
    anchor = max(2, min(4, len(series)))
    xs = [point[0] for point in series[:anchor]]
    ys = [point[1] for point in series[:anchor]]
    return sum(xs) / anchor, sum(ys) / anchor


def _wrist_onset(clip, joint, side, label):
    slot = JOINTS.index(joint)
    series = [body_points(frame)[slot] for frame in clip.frames]
    rest_x, rest_y = _rest_position(series)
    distances = [
        ((x - rest_x) ** 2 + (y - rest_y) ** 2) ** 0.5 for x, y in series
    ]
    onset = -1
    for candidate in range(len(clip.frames) - ONSET_HOLD + 1):
        if all(distances[candidate + step] > ONSET_THRESHOLD
               for step in range(ONSET_HOLD)):
            onset = candidate
            break
    if onset < 0:
        return {"side": side, "label": label, "joint": joint, "frame": None,
                "at": None, "magnitude": round(max(distances), 4),
                "evidence": "insufficient",
                "reason": label + "全程未出现超过静止位的持续运动，无法确定起动帧。"}
    return {"side": side, "label": label, "joint": joint, "frame": onset,
            "at": clip.frames[onset].at, "magnitude": round(distances[onset], 4),
            "evidence": "detected", "reason": ""}


def onset_analysis(clip):
    """Return per-wrist onset frames and the actual startup-order decision."""
    wrists = [_wrist_onset(clip, *spec) for spec in WRISTS]
    by_side = {row["side"]: row for row in wrists}
    intervals = [b.at - a.at for a, b in zip(clip.frames, clip.frames[1:])]
    stride = median(intervals) if intervals else 0

    missing = [row["side"] for row in wrists if row["evidence"] != "detected"]
    if missing:
        names = "、".join(SIDES[side] for side in missing)
        order = "undetermined"
        label = "起动顺序证据不足"
        leader = None
        reason = names + "缺少可确认的持续起动，无法判断哪只手先动。"
    else:
        left, right = by_side["left"], by_side["right"]
        gap = right["at"] - left["at"]
        if abs(gap) <= stride * SIMULTANEOUS_TOLERANCE:
            order, label, leader, reason = "together", "双腕同时起动", None, ""
        elif gap < 0:
            order, label, leader, reason = "left_first", "左腕先起动", "left", ""
        else:
            order, label, leader, reason = "right_first", "右腕先起动", "right", ""
    return {
        "order": order, "label": label, "leader": leader, "reason": reason,
        "tolerance_ms": round(stride * SIMULTANEOUS_TOLERANCE, 2),
        "median_stride_ms": stride, "wrists": wrists,
    }


def order_penalty(subject, exemplar):
    """Distance contribution that separates same-pose clips with different onsets."""
    subject_weak = subject["order"] == "undetermined"
    exemplar_weak = exemplar["order"] == "undetermined"
    if subject_weak and exemplar_weak:
        # Neither side offers ordering evidence: no contradiction to punish, so
        # the ordinary motion metrics decide the match on their own.
        return 0.0
    if subject_weak or exemplar_weak:
        # One-sided weak evidence is a soft penalty, never a deciding contradiction.
        return 0.15
    return 0.0 if subject["order"] == exemplar["order"] else 2.0
