# -*- coding: utf-8 -*-
"""
目标跟踪

- IoUTracker：多目标轻量跟踪（检测帧之间维持 ID，防止同一个方块重复触发抓取）
- KCFTracker：单目标 KCF 跟踪（OpenCV 自带实现不可用时自动跳过）
"""
import cv2


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(1e-6, area_a + area_b - inter)


class Track:
    __slots__ = ("id", "box", "color", "hits", "misses", "created", "score")

    def __init__(self, tid, box, color, score=0.0):
        self.id = tid
        self.box = box
        self.color = color
        self.score = score
        self.hits = 1
        self.misses = 0
        self.created = 0


class IoUTracker:
    def __init__(self, iou_thresh=0.3, max_misses=6):
        self.iou_thresh = iou_thresh
        self.max_misses = max_misses
        self.tracks = []
        self._next_id = 1

    def update(self, detections):
        """detections: [{'box','color'}] -> 当前有效 tracks"""
        unmatched = list(range(len(detections)))
        for tr in self.tracks:
            best_i, best_iou = -1, self.iou_thresh
            for i in unmatched:
                v = iou(tr.box, detections[i]["box"])
                if v > best_iou:
                    best_i, best_iou = i, v
            if best_i >= 0:
                det = detections[best_i]
                tr.box = det["box"]
                tr.color = det.get("color", tr.color)
                tr.score = det.get("score", tr.score)
                tr.hits += 1
                tr.misses = 0
                unmatched.remove(best_i)
            else:
                tr.misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        for i in unmatched:
            det = detections[i]
            self.tracks.append(Track(self._next_id, det["box"], det.get("color", "unknown"),
                                     det.get("score", 0.0)))
            self._next_id += 1
        return self.tracks

    def clear(self):
        self.tracks = []


class KCFTracker:
    """单目标 KCF；创建失败时 available=False。"""

    def __init__(self):
        self.tracker = None
        self.available = False
        factory = getattr(cv2, "TrackerKCF_create", None)
        if factory is None and hasattr(cv2, "legacy"):
            factory = getattr(cv2.legacy, "TrackerKCF_create", None)
        if factory is not None:
            try:
                self.tracker = factory()
                self.available = True
            except Exception:
                self.available = False

    def start(self, frame, box):
        if not self.available:
            return False
        x1, y1, x2, y2 = box
        try:
            self.tracker.init(frame, (int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
            return True
        except Exception:
            return False

    def update(self, frame):
        if not self.available:
            return None
        ok, box = self.tracker.update(frame)
        if not ok:
            return None
        x, y, w, h = box
        return (x, y, x + w, y + h)
