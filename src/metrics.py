"""One-class detection matching and pixel-mask metrics."""
import numpy as np


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    union = area_a + area_b - overlap
    return overlap / union if union else 0.0


def mask_scores(a, b):
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("Mask shapes differ")
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    total = a.sum() + b.sum()
    return float(intersection / union) if union else 0.0, float(2*intersection/total) if total else 0.0


def match_predictions(predictions, targets, scores, overlap=box_iou, threshold=0.5):
    """Return (prediction index, target index, IoU) in confidence order."""
    if len(predictions) != len(scores):
        raise ValueError("Every prediction needs a score")
    available = set(range(len(targets)))
    matches = []
    for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i)):
        if not available:
            break
        value, j = max((overlap(predictions[i], targets[j]), j) for j in available)
        if value >= threshold:
            matches.append((i, j, value))
            available.remove(j)
    return matches


def union_coverage(masks, shape):
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("Expected positive height and width")
    combined = np.zeros(shape, dtype=bool)
    for mask in masks:
        if np.shape(mask) != tuple(shape):
            raise ValueError("Mask must be at original image resolution")
        combined |= np.asarray(mask, dtype=bool)
    return float(100 * combined.mean())
