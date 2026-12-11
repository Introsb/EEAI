# -*- coding: utf-8 -*-
"""
HSV 色块检测（模型检测不到时的兜底）

机械臂上的相机视角与训练集（近距离特写）差异太大，PicoDet 经常 0 检出。
四色方块是高饱和色块，用 HSV 阈值 + 轮廓几何过滤更稳。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402


def _mask(hsv, ranges):
    h, s, v = cv2.split(hsv)
    valid = (((s >= 70) & (v >= 45)).astype(np.uint8)) * 255
    m = np.zeros_like(h, dtype=np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(h, lo, hi)
    return cv2.bitwise_and(m, valid)


def detect(frame, roi=None, min_area=900, max_area_ratio=0.35, fill_min=0.50):
    """返回 [{'label','color','score','box','area'}]；box 为全图坐标。"""
    h_img, w_img = frame.shape[:2]
    ox, oy = 0, 0
    if roi:
        x1, y1 = int(roi[0] * w_img), int(roi[1] * h_img)
        x2, y2 = int(roi[2] * w_img), int(roi[3] * h_img)
        frame = frame[y1:y2, x1:x2]
        ox, oy = x1, y1
        h_img, w_img = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)
    results = []
    for name, ranges in config.COLOR_RANGES.items():
        mask = _mask(hsv, ranges)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if w * h > max_area_ratio * w_img * h_img:
                continue
            if h == 0 or not (0.45 <= w / float(h) <= 2.2):
                continue
            fill = area / float(w * h)
            if fill < fill_min:
                continue
            results.append({
                "label": name,
                "color": name,
                "score": float(fill),
                "area": float(area),
                "box": (float(x + ox), float(y + oy), float(x + w + ox), float(y + h + oy)),
            })
    # 同色/异色重叠框去重
    results.sort(key=lambda r: r["area"], reverse=True)
    kept = []
    for r in results:
        if all(_iou(r["box"], k["box"]) < 0.35 for k in kept):
            kept.append(r)
    return kept


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(1e-6, area)


def draw(frame, det):
    x1, y1, x2, y2 = [int(v) for v in det["box"]]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, "%s %.0f" % (det["color"].upper(), det["area"]),
                (x1 + 2, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/det_real.jpg"
    img = cv2.imread(path)
    dets = detect(img, roi=(0.62, 0.15, 1.0, 0.95))
    print("blobs=%d" % len(dets))
    for d in dets:
        print("  %-6s area=%.0f box=(%d,%d,%d,%d)" % (
            d["color"], d["area"], *map(int, d["box"])))
        draw(img, d)
    cv2.imwrite("/tmp/blob.jpg", img)
