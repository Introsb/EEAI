# -*- coding: utf-8 -*-
"""Panel 离屏渲染测试：生成一张 1920x1080 面板截图。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

import config  # noqa: E402
from state import SortingMachine  # noqa: E402
from ui.panel import Panel  # noqa: E402


def main():
    m = SortingMachine()
    m.handle({"type": "cmd", "name": "start", "source": "test"})
    m.handle({"type": "cube", "color": "red"})
    m.handle({"type": "pick_done", "color": "red", "ok": True})
    m.handle({"type": "cube", "color": "yellow"})
    m.handle({"type": "pick_done", "color": "yellow", "ok": True})
    m.handle({"type": "gesture", "name": "ok", "conf": 0.92})

    frame = cv2.imread(os.path.join(config.AIBOX_ROOT, "实验", "实验4-数据标注",
                                    "dataset", "Images", "blue0.jpg"))
    if frame is None:
        frame = (0 * __import__("numpy").zeros((480, 640, 3))).astype("uint8")

    panel = Panel()
    img = panel.render(frame, m.snapshot(), {
        "fps": 24.8,
        "asr": "开始分拣",
        "reply": "好的，开始分拣",
        "gesture": "ok (0.92)",
        "sensors": {"connect": True, "rangeLaser": 128, "temp": 26.5, "humi": 48},
    })
    os.makedirs(config.SHOT_DIR, exist_ok=True)
    out = os.path.join(config.SHOT_DIR, "panel_test.png")
    cv2.imwrite(out, img)
    print("saved", out, img.shape)


if __name__ == "__main__":
    main()
