# -*- coding: utf-8 -*-
"""
视觉精度评估（在 AiBox 上跑）

用实验4的 VOC 标注集评估：
- 检测框是否命中（与 GT 的 IoU > 0.3）
- HSV 颜色判断是否正确
"""
import glob
import os
import random
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

import config  # noqa: E402
from vision import color as color_mod  # noqa: E402
from vision.detector import Detector  # noqa: E402
from vision.tracker import iou  # noqa: E402

DATA = os.path.join(config.AIBOX_ROOT, "实验", "实验4-数据标注", "dataset")
GT_MAP = {"blue_cube": "blue", "orange_cube": "red",
          "purple_cube": "purple", "yellow_cube": "yellow"}


def load_gt(xml_path):
    root = ET.parse(xml_path).getroot()
    out = []
    for o in root.iter("object"):
        name = o.findtext("name", "").strip()
        b = o.find("bndbox")
        box = tuple(float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        out.append((name, box))
    return out


def main(n=120, seed=0):
    random.seed(seed)
    detector = Detector(config.DET_MODEL_DIR, use_gpu=True, score_threshold=0.35)
    imgs = sorted(glob.glob(os.path.join(DATA, "Images", "*.jpg")))
    random.shuffle(imgs)
    imgs = imgs[:n]

    det_hit = det_total = 0
    color_ok = color_total = 0
    det_all = 0
    conf_mat = {}
    for path in imgs:
        name = os.path.splitext(os.path.basename(path))[0]
        xml = os.path.join(DATA, "Annotations", name + ".xml")
        if not os.path.exists(xml):
            continue
        gts = load_gt(xml)
        if not gts:
            continue
        frame = cv2.imread(path)
        dets = detector.predict(frame)
        det_all += len(dets)
        used = set()
        for gt_name, gt_box in gts:
            if gt_name not in GT_MAP:
                continue
            det_total += 1
            best = None
            for di, d in enumerate(dets):
                v = iou(gt_box, d["box"])
                if best is None or v > best[0]:
                    best = (v, d, di)
            if not best or best[0] < 0.3:
                conf_mat[(GT_MAP[gt_name], "MISS")] = conf_mat.get((GT_MAP[gt_name], "MISS"), 0) + 1
                continue
            det_hit += 1
            used.add(best[2])
            info = color_mod.classify(frame, best[1]["box"])
            color_total += 1
            expect = GT_MAP[gt_name]
            got = info["color"]
            conf_mat[(expect, got)] = conf_mat.get((expect, got), 0) + 1
            if got == expect:
                color_ok += 1
        fp = len(dets) - len(used)

    print("\n========== 视觉评估 ==========")
    print("样本图片: %d" % len(imgs))
    print("检测召回率: %d/%d = %.1f%%" % (det_hit, det_total, 100.0 * det_hit / max(1, det_total)))
    print("检测精确率(粗略): %d/%d = %.1f%%" % (det_hit, det_all, 100.0 * det_hit / max(1, det_all)))
    print("平均每图误检: %.1f" % ((det_all - det_hit) / max(1, len(imgs))))
    print("颜色准确率: %d/%d = %.1f%%" % (color_ok, color_total, 100.0 * color_ok / max(1, color_total)))
    print("混淆统计:")
    for k in sorted(conf_mat):
        print("  %-8s -> %-8s : %d" % (k[0], k[1], conf_mat[k]))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
