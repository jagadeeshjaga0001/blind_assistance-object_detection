
from typing import Tuple
import config


def get_position(x_center: float, frame_width: int) -> str:
    """Map a box's horizontal center to 'left', 'center', or 'right'."""
    ratio = x_center / frame_width
    if ratio < config.LEFT_ZONE_RATIO:
        return "left"
    if ratio > config.RIGHT_ZONE_RATIO:
        return "right"
    return "center"


def get_distance_category(box_area: float, frame_area: float) -> str:
    """
    Estimate qualitative distance from how much of the frame the object's
    bounding box occupies. This needs no camera calibration and works
    reasonably well for a walking-speed assistive scenario.
    """
    ratio = box_area / frame_area
    if ratio >= config.DISTANCE_THRESHOLDS["very close"]:
        return "very close"
    if ratio >= config.DISTANCE_THRESHOLDS["close"]:
        return "close"
    if ratio >= config.DISTANCE_THRESHOLDS["nearby"]:
        return "nearby"
    return "far"


def describe_detection(
    label: str,
    xyxy: Tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
) -> dict:
    """
    Build a structured description of one detection:
    label, position (left/center/right), distance category, and the raw
    box area ratio (useful for prioritizing which objects to announce
    first when several are detected in the same frame).
    """
    x1, y1, x2, y2 = xyxy
    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)
    box_area = box_w * box_h
    frame_area = float(frame_width * frame_height)

    x_center = x1 + box_w / 2
    position = get_position(x_center, frame_width)
    distance = get_distance_category(box_area, frame_area)
    area_ratio = box_area / frame_area if frame_area else 0.0

    return {
        "label": label,
        "position": position,
        "distance": distance,
        "area_ratio": area_ratio,
    }


def build_sentence(detection: dict) -> str:
    """Turn a detection dict into a natural spoken sentence."""
    label = detection["label"]
    position = detection["position"]
    distance = detection["distance"]

    if distance == "very close":
        return f"Warning! {label} very close, {position}."
    return f"{label} {distance}, {position}."
