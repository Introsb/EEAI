# -*- coding: utf-8 -*-
"""HSV 颜色识别：检测框内取中心区域，按色相判定 红/黄/蓝/紫。"""
import cv2
import numpy as np

import config


def _range_mask(h, ranges):
    mask = np.zeros_like(h, dtype=bool)
    for lo, hi in ranges:
        mask |= (h >= lo) & (h <= hi)
    return mask


def classify(frame, box, margin=0.08, debug=False):
    """返回 {'color': red/yellow/blue/purple/unknown, 'ratio': float, 'counts': {...}}"""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1 = int(max(0, x1 + w * margin))
    x2 = int(min(w_img, x2 - w * margin))
    y1 = int(max(0, y1 + h * margin))
    y2 = int(min(h_img, y2 - h * margin))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return {"color": "unknown", "ratio": 0.0, "counts": {}}

    # 只取中心 60%，避开方块边缘与背景
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    half_w, half_h = max(4, (x2 - x1) // 4), max(4, (y2 - y1) // 4)
    crop = frame[max(0, cy - half_h):cy + half_h, max(0, cx - half_w):cx + half_w]
    if crop.size == 0:
        return {"color": "unknown", "ratio": 0.0, "counts": {}}

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    valid = (sat >= config.S_MIN) & (val >= config.V_MIN)
    total = int(valid.sum())
    if total < 30:
        return {"color": "unknown", "ratio": 0.0, "counts": {}}

    counts = {}
    for name, ranges in config.COLOR_RANGES.items():
        counts[name] = int((_range_mask(hue, ranges) & valid).sum())

    best = max(counts, key=counts.get)
    ratio = counts[best] / float(total)
    color = best if ratio >= config.COLOR_MIN_RATIO else "unknown"

    if debug:
        return {"color": color, "ratio": ratio, "counts": counts,
                "hue": float(np.median(hue[valid])) if total else -1}
    return {"color": color, "ratio": ratio, "counts": counts}


def draw(frame, box, color, ratio=1.0, text=None):
    x1, y1, x2, y2 = [int(v) for v in box]
    palette = {"red": (60, 60, 220), "yellow": (60, 200, 220), "blue": (220, 120, 40),
               "purple": (200, 80, 160), "unknown": (160, 160, 160)}
    c = palette.get(color, (160, 160, 160))
    cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
    text = text or ("%s %.0f%%" % (color.upper(), ratio * 100))
    cv2.putText(frame, text, (x1 + 2, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    return frame
