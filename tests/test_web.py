# -*- coding: utf-8 -*-
"""Web 控制台与轻量 Panel 冒烟测试。"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bus import EventBus  # noqa: E402
from state import SortingMachine  # noqa: E402
from ui.panel import Panel  # noqa: E402
from ui.web import WebPanel  # noqa: E402


class _MockArgs:
    dry_run = True


class _MockArm:
    def __init__(self):
        self.belt = False

    def conveyor(self, on):
        self.belt = bool(on)


class _MockApp:
    def __init__(self):
        self.args = _MockArgs()
        self.bus = EventBus()
        self.machine = SortingMachine()
        self.arm = _MockArm()
        self.fps = 26.4
        self.asr_text = "开始分拣"
        self.reply_text = "好的，开始分拣"
        self.gesture_text = "ok 94%"
        self.sensors = {"connect": True, "rangeLaser": 120, "temp": 25.2, "humi": 45}
        self.det_count = 2

    def log(self, text):
        pass


def main():
    app = _MockApp()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[100:200, 100:200] = (53, 67, 234)

    # 1. Panel 离屏渲染 & 脏检查性能验证
    panel = Panel()
    snap = app.machine.snapshot()
    extra = {"fps": 26.4, "sensors": app.sensors, "web_port": 8080}
    out = panel.render(frame, snap, extra)
    assert out.shape == (1080, 1920, 3), "unexpected panel shape: %s" % (out.shape,)
    ts1 = panel._canvas_ts
    panel.update_overlay(snap, extra)
    assert panel._canvas_ts == ts1, "dirty-check failed: redundant redraw occurred"

    t0 = time.time()
    for _ in range(30):
        panel.compose(frame)
    avg_ms = (time.time() - t0) / 30.0 * 1000.0
    print("Panel compose avg: %.2f ms/frame" % avg_ms)

    # 2. WebPanel API 验证
    port = 18088
    web = WebPanel(app, host="127.0.0.1", port=port)
    web.update_frame(frame)
    web.start()
    try:
        # 端口冲突保护验证
        dup = WebPanel(app, host="127.0.0.1", port=port)
        dup.start()
        assert dup._server is None, "duplicate port should fail gracefully"

        base = "http://127.0.0.1:%d" % port
        with urllib.request.urlopen(base + "/", timeout=3) as r:
            html = r.read().decode("utf-8")
            assert r.status == 200 and "Smart Sorting" in html

        with urllib.request.urlopen(base + "/api/state", timeout=3) as r:
            st = json.loads(r.read().decode("utf-8"))
            assert st["state"] == "IDLE" and st["fps"] == 26.4 and st["det_count"] == 2

        with urllib.request.urlopen(base + "/api/snap", timeout=3) as r:
            jpg = r.read()
            assert jpg[:2] == b"\xff\xd8", "expected JPEG header"

        # 有效指令
        req = urllib.request.Request(
            base + "/api/cmd",
            data=json.dumps({"cmd": "start"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as r:
            res = json.loads(r.read().decode("utf-8"))
            assert res["ok"] is True
        ev = app.bus.get(timeout=0.5)
        assert ev and ev["type"] == "cmd" and ev["name"] == "start" and ev["source"] == "web"

        # 传送带控制
        req2 = urllib.request.Request(
            base + "/api/cmd",
            data=json.dumps({"cmd": "belt", "on": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=3) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True
        assert app.arm.belt is True

        # 非法指令被拒绝
        bad = urllib.request.Request(
            base + "/api/cmd",
            data=json.dumps({"cmd": "rm_rf"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        rejected = False
        try:
            urllib.request.urlopen(bad, timeout=3)
        except urllib.error.HTTPError as e:
            rejected = (e.code == 400)
        assert rejected, "invalid command was not rejected with 400"
        print("WebPanel API checks: PASS")
    finally:
        web.stop()


if __name__ == "__main__":
    main()
