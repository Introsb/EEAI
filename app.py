# -*- coding: utf-8 -*-
"""
智能仓储物流分拣系统 - 主程序

用法：
  sudo python3 app.py                 # 真实硬件 + 摄像头
  sudo python3 app.py --dry-run       # 不接硬件，模拟机械臂/传送带
  sudo python3 app.py --headless --seconds 20   # 无窗口跑测试，截图保存
  sudo python3 app.py --source video --path demo.mp4
  sudo python3 app.py --web                    # 同时开网页控制台（端口见 --web-port）
"""
import argparse
import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
import traceback

# 自愈：如果 cv2 是空壳（没带 PYTHONPATH 启动），带正确环境重新执行自己
try:
    import cv2 as _cv2
except Exception:
    _cv2 = None
if (_cv2 is None or not hasattr(_cv2, "VideoCapture")) and os.environ.get("SORTING_REEXEC") != "1":
    _env = os.environ.copy()
    _env["PYTHONPATH"] = "/usr/local/lib/python3.8/site-packages:" + _env.get("PYTHONPATH", "")
    _env["LD_LIBRARY_PATH"] = "/usr/local/lib:" + _env.get("LD_LIBRARY_PATH", "")
    _env["SORTING_REEXEC"] = "1"     # 只重试一次：带上环境还是不行就别无限重启
    os.execve(sys.executable, [sys.executable] + sys.argv, _env)

import cv2
import numpy as np

import config
from bus import EventBus
from control.arm import ArmController
from state import SortingMachine
from ui.panel import Panel
from vision import color as color_mod
from vision.gesture import GestureRecognizer, GestureVoter
from vision.tracker import IoUTracker, iou
from vision import blobs

WINDOW = "Smart Sorting"
READ_RETRIES = 30          # 视频源连续读不到多少帧才算真断了（摄像头偶尔丢一帧很常见）


class App:
    def __init__(self, args):
        self.args = args
        self.bus = EventBus()
        self.machine = SortingMachine()
        self.machine.log_fn = self.log
        use_panel = bool(getattr(args, "panel", False) or getattr(args, "headless", False))
        self.panel = Panel() if use_panel else None
        self._ui_proc = None
        self.tracker = IoUTracker()
        self.arm = ArmController(dry_run=args.dry_run, logger=self.log)
        self.detector = None
        self.gesture = None
        self.gesture_proc = None
        self.voter = GestureVoter()
        self.voice = None
        self.running = True
        self.frame = None
        self.fps = 0.0
        self.asr_text = ""
        self.reply_text = ""
        self.gesture_text = ""
        self.intent_info = None       # 最近一次语音意图 (意图, 来源, 颜色)，给 Panel 展示
        self.sensors = {}
        self.last_pick = 0.0
        self.pick_thread = None
        self.det_count = 0
        self.disagree = 0
        self.total_frames = 0
        self.last_pick_done = 0.0
        self._guard_stop = False     # 安全停带：方块到了但暂时不能抓
        self._verify_at = 0.0
        self._verify_color = None
        self._pick_dx = 0.0           # 视觉触发抓取时的横向偏差，只给紧接着的那一次抓取用
        self.web = None               # 网页控制台，加 --web 才有
        self.tune_stop = False
        self._last_cy = {}
        self._tune_measure_at = 0.0
        self.t_start = time.time()
        self._shot_ts = 0.0
        self._bad_reads = 0
        self._window_seen = False
        self._stopping = False        # 收尾中：抓取线程在动作之间看到它就提前收手
        self._shutdown_done = False
        os.makedirs(config.LOG_DIR, exist_ok=True)
        os.makedirs(config.SHOT_DIR, exist_ok=True)

    # ---------------- 日志 ----------------
    def log(self, text):
        line = "%s  %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), text)
        print(line, flush=True)
        try:
            with open(os.path.join(config.LOG_DIR, "app.log"), "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    # ---------------- 初始化 ----------------
    def setup(self):
        self.log("=== 智能仓储物流分拣系统启动 ===")
        self.log("模式: %s | 数据源: %s" % ("dry-run" if self.args.dry_run else "实机", self.args.source))
        if self.args.source in ("images", "video") and not self.args.path:
            raise RuntimeError("--source %s 需要用 --path 指定图片目录 / 视频文件" % self.args.source)
        self.detector = None
        if config.VISION_MODE in ("model", "hybrid"):
            from vision.detector import Detector
            self.log("视觉模式: %s（加载 Paddle 模型）" % config.VISION_MODE)
            self.detector = Detector(config.DET_MODEL_DIR, use_gpu=self.args.gpu,
                                     score_threshold=config.DET_SCORE, logger=self.log)
            self.log("检测模型预热中...")
            t0 = time.time()
            self.detector.warmup(np.zeros((config.FRAME_H, config.FRAME_W, 3), np.uint8))
            self.log("预热完成，用时 %.1fs" % (time.time() - t0))
        else:
            self.log("视觉模式: HSV 色块检测（不加载模型，速度快）")
        if not self.args.no_gesture:
            self.gesture = GestureRecognizer(logger=self.log,
                                             use_gpu=config.USE_GPU or self.args.gpu)
            self._start_deep_gesture()
        self.arm.connect()
        if self.arm.connected:
            self.log("机械臂初始化到观察位 photoTrans")
            self.arm.conveyor(False)
            self.arm.arm("photoTrans")
            self.log("观察位就绪")
        if not self.args.no_voice:
            from voice.asr_tts import VoiceService
            self.voice = VoiceService(self.bus, self._voice_snapshot, logger=self.log)
            self.voice.start()
        self.cap = self._open_source()
        self.log("数据源已打开: %s" % self.args.source)
        if not getattr(self.args, "no_web", False):
            from ui.web import WebPanel
            web = WebPanel(self, port=self.args.web_port)
            web.start()               # 端口被占时只记日志，不抛异常
            self.web = web if web.running else None
            if (self.web and not self.args.headless
                    and not getattr(self.args, "no_window", False)
                    and not getattr(self.args, "panel", False)):
                self._open_native_ui(self.args.web_port)
        if self.args.autostart:
            self.bus.put("cmd", name="start", source="boot")

    def _voice_snapshot(self):
        """语音识别时用的快照：状态机数据 + 实时传感器数据。"""
        snap = self.machine.snapshot()
        try:
            snap["sensors"] = self.arm.sensors()
        except Exception:
            snap["sensors"] = {}
        return snap

    def _open_native_ui(self, port):
        """在 AiBox 屏幕直接打开原生 GTK WebView 全屏展示新版 React 前端。"""
        if not os.environ.get("DISPLAY"):
            return
        win_script = os.path.join(config.BASE_DIR, "ui", "window.py")
        url = "http://127.0.0.1:%d" % port
        if os.path.exists(win_script):
            # 等 web 服务真正监听后再开窗，避免 WebKit 加载到“连接被拒绝”的白屏
            t0 = time.time()
            while time.time() - t0 < 6.0:
                try:
                    with socket.create_connection(("127.0.0.1", int(port)), timeout=0.3):
                        break
                except OSError:
                    time.sleep(0.1)
            try:
                self._ui_proc = subprocess.Popen(
                    [sys.executable, win_script, url],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                self.log("[UI] 已启动原生全屏前端窗口: %s" % url)
            except Exception as exc:
                self.log("[UI] 原生前端窗口启动失败: %s" % exc)

    def _open_source(self):
        if self.args.source == "images":
            return ImageSource(self.args.path)
        if self.args.source == "video":
            cap = cv2.VideoCapture(self.args.path)
            if not cap.isOpened():
                raise RuntimeError("视频打不开: %s" % self.args.path)
            return cap
        dev = self.args.device or config.CAMERA_DEV
        self.log("打开摄像头: %s" % dev)
        cap = cv2.VideoCapture(dev)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_H)
        if not cap.isOpened():
            self.log("摄像头 %s 打不开，尝试 /dev/rgbCamera" % dev)
            cap = cv2.VideoCapture("/dev/rgbCamera")
        return cap

    # ---------------- 主循环 ----------------
    def run(self):
        try:
            self.setup()
            self._loop()
        finally:
            self.shutdown()      # Ctrl+C、关窗口、中途出错都要走到这里：停带、关串口

    def _loop(self):
        t0 = time.time()
        frames = 0
        fps_t0 = time.time()
        last_demo = 0.0
        idx = 0
        t_read = t_vision = t_render = t_other = 0.0
        n_prof = 0
        t_tick = 0.0
        while self.running:
            t_frame = time.time()

            if not self.args.headless and getattr(self, "_window_ready", False):
                # 用户点了窗口的关闭键就正常退出。有的后端一直读不到可见性，所以以"先见过、后消失"为准
                try:
                    visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
                except Exception:
                    visible = False
                if self._window_seen and not visible:
                    self.log("窗口已关闭")
                    break
                self._window_seen = self._window_seen or visible

            _t0 = time.time()
            ok, frame = self._read()
            d_read = time.time() - _t0
            t_read += d_read
            if not ok or frame is None:
                # 摄像头偶尔丢一帧很常见：先重试，连续读不到才算真断了
                self._bad_reads += 1
                if self._bad_reads < READ_RETRIES:
                    time.sleep(0.02)
                    continue
                self.log("视频源连续 %d 次读不到画面，退出" % self._bad_reads)
                break
            self._bad_reads = 0
            self.frame = frame
            frames += 1
            self.total_frames += 1
            idx += 1

            if frames % 30 == 0:
                now = time.time()
                inst = frames / max(1e-6, now - fps_t0)
                self.fps = inst if self.fps == 0 else 0.8 * self.fps + 0.2 * inst
                frames = 0
                fps_t0 = now

            _t1 = time.time()
            if idx % config.DET_INTERVAL == 0:
                self._vision_step(frame)
            d_vision = time.time() - _t1
            t_vision += d_vision

            self._gesture_step(frame, idx)
            self._auto_recover()
            self._poll_cmd()
            if time.time() - t_tick >= 1.0:      # 给状态机的抓取看门狗报时
                t_tick = time.time()
                self.bus.put("tick")
            self._pump_events()

            if self.args.demo and time.time() - last_demo > 4.0 and self.machine.state.value == "RUNNING":
                last_demo = time.time()
                c = random.choice(list(self.machine.counts))
                self.bus.put("cube", color=c, source="demo")

            _t2 = time.time()
            self._render(frame)
            d_render = time.time() - _t2
            t_render += d_render

            if self.args.demo:
                pass
            if not self.args.headless and self.panel is not None:
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                keymap = {ord("s"): "start", ord("p"): "pause", ord("r"): "resume",
                          ord("x"): "stop", ord("1"): "single", ord("c"): "query"}
                if key in keymap:
                    self.bus.put("cmd", name=keymap[key], source="keyboard")

            if self.args.seconds and time.time() - t0 > self.args.seconds:
                self.log("到达运行时长，退出")
                break
            if not self.args.headless:
                pass
            time.sleep(0.005)

            # 性能日志记在一轮的最后：other = 这一轮去掉读帧 / 视觉 / 渲染后剩下的全部时间（含按键处理和 sleep），
            # 所以 total 就是真实的主循环周期
            t_other += (time.time() - t_frame) - d_read - d_vision - d_render
            n_prof += 1
            if n_prof % 5 == 0:
                self.log("[Prof] read=%.0f vision=%.0f render=%.0f other=%.0f total=%.0fms" % (
                    t_read / 5 * 1000, t_vision / 5 * 1000, t_render / 5 * 1000,
                    t_other / 5 * 1000, (t_read + t_vision + t_render + t_other) / 5 * 1000))
                t_read = t_vision = t_render = t_other = 0.0

    def _read(self):
        if isinstance(self.cap, ImageSource):
            return self.cap.read()
        return self.cap.read()

    # ---------------- 视觉 ----------------
    def _vision_step(self, frame):
        items = []
        if self.detector is not None:
            for det in self.detector.predict(frame):
                x1, y1, x2, y2 = det["box"]
                w_img, h_img = frame.shape[1], frame.shape[0]
                area_ratio = (x2 - x1) * (y2 - y1) / float(w_img * h_img)
                if not (config.MIN_BOX_RATIO <= area_ratio <= config.MAX_BOX_RATIO):
                    continue
                info = color_mod.classify(frame, det["box"])
                label = det["label"] if det["label"] in config.COLOR_NAMES_CN else None
                if config.COLOR_SOURCE == "hsv" or label is None:
                    color = info["color"]
                else:
                    color = label
                    if info["color"] != "unknown" and info["color"] != label:
                        self.disagree += 1
                        if config.REQUIRE_COLOR_AGREE:
                            continue
                if color == "unknown":
                    continue
                items.append({"box": det["box"], "color": color, "score": det["score"],
                              "ratio": info["ratio"], "label": det["label"]})

        if self.detector is None or config.VISION_MODE == "hybrid":
            for d in blobs.detect(frame, roi=config.BLOB_ROI):
                items.append({"box": d["box"], "color": d["color"],
                              "score": d["score"], "label": d["color"]})

        items.sort(key=lambda x: x["score"], reverse=True)
        kept = []
        for it in items:
            if all(iou(it["box"], k["box"]) < 0.5 for k in kept):
                kept.append(it)
        items = kept
        self.det_count = len(items)
        tracks = self.tracker.update(items)
        self.tracks = tracks

        now = time.time()
        if self._tune_measure_at and now >= self._tune_measure_at:
            self._tune_measure_at = 0.0
            for d in blobs.detect(frame, roi=config.BLOB_ROI):
                cx = (d["box"][0] + d["box"][2]) / 2 / frame.shape[1]
                cy = (d["box"][1] + d["box"][3]) / 2 / frame.shape[0]
                self.log("[Tune] 停稳后 %s 中心=(%.3f, %.3f)" % (d["color"], cx, cy))

        if self.tune_stop:
            for tr in tracks:
                if tr.hits < 2:
                    continue
                if self._in_pick_zone(tr.box):
                    self.arm.conveyor(False)
                    self.tune_stop = False
                    self._tune_measure_at = now + 1.0
                    cx = (tr.box[0] + tr.box[2]) / 2 / frame.shape[1]
                    cy = (tr.box[1] + tr.box[3]) / 2 / frame.shape[0]
                    self.log("[Tune] 触发停带 %s 中心=(%.3f, %.3f)" % (tr.color, cx, cy))
                    break
            return

        sx, sy = self._stop_point()

        # 安全防线：方块已到抓取区，但此刻抓不了（机械臂忙 / 冷却中 / 刚抓完），
        # 先把传送带停住，避免方块被继续送走、掉出传送带。
        if self.machine.state.value == "RUNNING" and not self.machine.arm_busy and not self.tune_stop:
            blocked = (now - self.last_pick < config.PICK_COOLDOWN
                       or now - self.last_pick_done < 2.0)
            in_zone = [tr for tr in tracks if tr.hits >= 2 and self._in_pick_zone(tr.box)]
            if in_zone and blocked:
                if not self._guard_stop:
                    self._guard_stop = True
                    self.arm.conveyor(False)
                    self.log("[Guard] 方块已到抓取区但暂时不能抓，先停带防掉")
            elif self._guard_stop and not in_zone:
                self._guard_stop = False
                self.arm.conveyor(True)
                self.log("[Guard] 抓取区已空，恢复送带")

        for tr in tracks:
            if tr.hits < config.PICK_CONFIRM_FRAMES:
                continue
            if now - self.last_pick < config.PICK_COOLDOWN:
                break
            cx = (tr.box[0] + tr.box[2]) / 2 / frame.shape[1]
            cy = (tr.box[1] + tr.box[3]) / 2 / frame.shape[0]
            prev = self._last_cy.get(tr.id)
            self._last_cy[tr.id] = cy
            crossed = prev is not None and abs(cx - sx) <= config.STOP_TOL_X and prev > sy >= cy
            if not (self._in_pick_zone(tr.box) or crossed):
                continue
            if self.machine.arm_busy or self.machine.state.value != "RUNNING":
                continue
            # 抓取完成后 2s 内不检测，避免手臂回位时画面扫过电路板误触发
            if now - self.last_pick_done < 2.0:
                continue
            self.last_pick = now
            cx = (tr.box[0] + tr.box[2]) / 2 / frame.shape[1]
            cy = (tr.box[1] + tr.box[3]) / 2 / frame.shape[0]
            self._pick_dx = cx - sx
            self.log("[Trigger] %s center=(%.3f, %.3f) dx=%.3f" % (tr.color, cx, cy, cx - sx))
            self.bus.put("cube", color=tr.color, source="vision", track=tr.id)
            break

    def _stop_point(self):
        """/tmp/stop_point.json 可实时改停带点，格式 [x, y]。"""
        try:
            if os.path.exists("/tmp/stop_point.json"):
                with open("/tmp/stop_point.json") as f:
                    pts = json.load(f)
                return float(pts[0]), float(pts[1])
        except Exception:
            pass
        return config.STOP_POINT

    def _in_pick_zone(self, box):
        """方块中心是否到达停带点窗口。"""
        h, w = self.frame.shape[:2]
        cx = (box[0] + box[2]) / 2.0 / w
        cy = (box[1] + box[3]) / 2.0 / h
        sx, sy = self._stop_point()
        return abs(cx - sx) <= config.STOP_TOL_X and abs(cy - sy) <= config.STOP_TOL_Y

    def _start_deep_gesture(self):
        """启动第二个摄像头的手势进程（venv39 + MediaPipe，独立进程，避免拖慢主循环）。"""
        script = os.path.join(config.BASE_DIR, "gesture_worker.py")
        py = "/root/venv39/bin/python"
        if not (os.path.exists(script) and os.path.exists(py)):
            self.log("[Gesture] 第二摄像头手势不可用（缺 gesture_worker.py 或 venv39）")
            return
        try:
            logf = open(os.path.join(config.LOG_DIR, "gesture_worker.log"), "a", buffering=1, encoding="utf-8")
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)   # venv39 的 cv2 不能被系统 3.8 的 PYTHONPATH 污染
            self.gesture_proc = subprocess.Popen(
                [py, "-u", script], stdout=logf, stderr=logf,
                stdin=subprocess.DEVNULL, cwd=config.BASE_DIR, env=env)
            self.log("[Gesture] 第二摄像头手势已启动: %s" % config.GESTURE_CAMERA)
        except Exception as exc:
            self.log("[Gesture] 第二摄像头手势启动失败: %s" % exc)

    def _stop_deep_gesture(self):
        p = getattr(self, "gesture_proc", None)
        if p and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass

    def _poll_gesture_status(self):
        try:
            with open("/tmp/gesture_status.json", encoding="utf-8") as f:
                d = json.load(f)
            if time.time() - float(d.get("ts", 0)) < 3.0:
                self.gesture_text = "%s %.0f%%" % (d.get("label", ""), float(d.get("score", 0)) * 100)
            else:
                self.gesture_text = ""
        except Exception:
            self.gesture_text = ""

    def _gesture_step(self, frame, idx):
        if not self.gesture or not self.gesture.available:
            if idx % 5 == 0:
                self._poll_gesture_status()
            return
        if idx % 3 != 0:
            return
        label, prob = self.gesture.predict(frame)
        if label:
            self.gesture_text = "%s %.0f%%" % (label, prob * 100)
        ev = self.voter.push(label, prob)
        if ev:
            self.bus.put("gesture", name=ev["name"], conf=ev["conf"], source="gesture")
            self.log("手势触发: %s" % ev["name"])

    def _auto_recover(self):
        """分拣途中的抓取失败后自动恢复，避免一个失败卡死整条线。"""
        m = self.machine
        if m.state.value == "ERROR" and m.error_at and m.auto_resume:
            if time.time() - m.error_at > 3.0:
                self.log("[AutoRecover] 失败 3s，自动继续分拣")
                m.error_at = 0.0
                # 单次模式失败后回到单次模式，不会悄悄变成连续分拣
                self.bus.put("cmd", name="single" if m.single_mode else "start", source="auto")

    def _poll_cmd(self):
        """远程控制：echo start > /tmp/sorting_cmd"""
        path = config.CMD_FILE
        if not os.path.exists(path):
            return
        try:
            with open(path, encoding="utf-8") as f:
                name = f.read().strip()
            os.remove(path)
        except Exception:
            return
        parts = name.split()
        if parts and parts[0] == "calib":
            self._calib_dump()
            return
        if parts and parts[0] == "snap":
            cv2.imwrite(os.path.join(config.SHOT_DIR, "snap.jpg"), self.frame)
            self.log("[CmdFile] 已保存快照 snaps")
            return
        if parts and parts[0] in ("photo", "phototrans"):
            self.log("[CmdFile] 观察位 photoTrans")
            self.arm.arm("photoTrans")
            cv2.imwrite(os.path.join(config.SHOT_DIR, "photo_pose.jpg"), self.frame)
            self.log("[CmdFile] 观察位就位，已保存 shots/photo_pose.jpg")
            return
        if parts and parts[0] == "back":
            self.arm.belt_raw(0.02)
            self.log("[CmdFile] 传送带后退 3s")
            time.sleep(3.0)
            self.arm.belt_raw(0.0)
            return
        if parts and parts[0] == "tunestop":
            self.tune_stop = True
            self.log("[Tune] 开始：送料→到点停带（不抓）")
            self.arm.conveyor(True)
            return
        if parts and parts[0] == "belt" and len(parts) > 1:
            on = parts[1] in ("on", "1", "start")
            self.log("[CmdFile] 传送带 %s" % ("开" if on else "停"))
            self.arm.conveyor(on)
            return
        mapping = {"start": "start", "pause": "pause", "resume": "resume",
                   "stop": "stop", "single": "single", "query": "query"}
        if parts and parts[0] == "pick" and len(parts) > 1:
            self.log("[CmdFile] pick %s" % parts[1])
            self.bus.put("cmd", name="pick", color=parts[1], source="cmd_file")
        elif parts and parts[0] in mapping:
            self.log("[CmdFile] %s" % name)
            self.bus.put("cmd", name=mapping[parts[0]], source="cmd_file")

    def _calib_dump(self):
        """输出当前画面里各方块的中心（归一化坐标），用于标定停带点。"""
        if self.frame is None:
            return
        h, w = self.frame.shape[:2]
        dets = blobs.detect(self.frame, roi=config.BLOB_ROI)
        self.log("[Calib] 画面内色块 %d 个" % len(dets))
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            self.log("[Calib] %s area=%.0f center=(%.3f, %.3f)" % (
                d["color"], d["area"], cx, cy))
        cv2.imwrite(os.path.join(config.SHOT_DIR, "calib.jpg"), self.frame)

    # ---------------- 事件 ----------------
    def _pump_events(self):
        for ev in self.bus.drain():
            if ev["type"] in ("asr",):
                self.asr_text = ev.get("text", "")
                continue
            if ev["type"] == "pick_done":
                self.last_pick_done = time.time()
            if ev.get("source") == "voice":   # 语音意图及其来源（DeepSeek / 本地关键词），给 Panel 展示
                self.intent_info = (ev.get("name", ev["type"]), ev.get("via", ""), ev.get("color"))
            if ev["type"] == "chat":
                self.reply_text = ev.get("reply", "")
                continue
            if ev["type"] == "cmd":
                name = ev.get("name")
                if name == "pause" and self.voice:
                    self.voice.mute()          # 按 P 立即闭嘴
                elif name in ("start", "resume") and self.voice:
                    self.voice.unmute()
            actions = self.machine.handle(ev)
            for act in actions:
                self._exec(act)

    def _exec(self, act):
        kind = act.get("kind")
        if kind == "conveyor":
            # 只有明确返回 False 才算下发失败（包了一层的控制器可能不返回值，别误判成故障停线）
            if self.arm.conveyor(act["on"]) is not False:
                if act["on"]:
                    self._guard_stop = False
                return
            if act["on"]:
                self.bus.put("error", msg="传送带启动失败", source="app")   # 开不了带就别显示"分拣中"
            else:
                self.log("[App] 停带指令下发失败，请检查串口 / 下位机")
        elif kind == "say":
            text = act.get("text", "")
            self.reply_text = text
            self.log("[播报] " + text)
            if self.voice and self.voice.available:
                self.voice.say(text)
        elif kind == "pick":
            self._start_pick(act["color"])

    def _start_pick(self, color):
        if self.pick_thread and self.pick_thread.is_alive():
            self.pick_thread.join(timeout=1.0)
        if self.pick_thread and self.pick_thread.is_alive():
            self.log("抓取未结束，忽略新目标")
            self.bus.put("pick_done", color=color, ok=False)
            return
        self.pick_thread = threading.Thread(target=self._pick_worker, args=(color,), daemon=True)
        self.pick_thread.start()

    def _pick_worker(self, color):
        """抓取线程入口。不管中途出什么错都要回一个 pick_done，否则状态机会一直以为机械臂忙。"""
        try:
            self._pick_sequence(color)
        except Exception:
            self.log("[Arm] 抓取流程异常:\n" + traceback.format_exc())
            if not self._stopping:
                self.bus.put("pick_done", color=color, ok=False, source="arm")

    def _pick_sequence(self, color):
        """抓 → 抬升 → 放置 → 回观察位 → 视觉校验。退出过程中只做完手上的动作，不再开始新的。"""
        site = config.COLOR_TO_SITE[color]
        grab = "grapTransA"
        self.log("抓取序列: %s -> %s -> photoTrans(观察位)" % (grab, site))
        if not self.arm.wait_belt_stopped(2.0):
            self.log("[Arm] 警告: 2s 内未读到带速归零，仍然再等 1s 让方块稳定")
        time.sleep(1.0)   # 停带后等方块稳定再落爪
        if self._stopping:
            return
        dx = self._pick_dx
        # 绿色用专属抬升（观察位夹取态）；其他颜色保持原抬升位姿
        lift = config.LIFT_POSE_GREEN if color == "green" else config.LIFT_POSE
        self.log("[Lift] 抬升 %s -> %s" % (color, tuple(lift)))
        self._pick_dx = 0.0      # 横向补偿只给这次视觉触发的抓取用；手动抓取没有定位，走默认抓取位
        if self.arm.uart is not None and abs(dx) > 0.005:
            custom = self.arm.grab_actions_for(dx)
            # 抓取组后紧跟抬升位姿，保证先抬升再旋转底座
            custom = tuple(custom) + (tuple(lift),)
            self.arm.uart.setArmActions(custom)
            time.sleep(0.1)
            # 等动作组结束
            t0 = time.time()
            while self.arm.busy() and time.time() - t0 < config.ARM_TIMEOUT:
                time.sleep(0.05)
            ok = not self.arm.busy()     # 超时了还在动就不算成功
        else:
            ok = self.arm.arm(grab, lift_pose=lift)
        if ok:
            if self._stopping:
                self.log("退出中，中止抓取流程")
                return
            ok = self.arm.arm(site)
            if self._stopping:
                return               # 方块已经放好，退出时不必再回观察位做校验
        # 回到观察位，等相机稳定后做视觉校验（此时传送带仍是停的）
        self.arm.arm("photoTrans")
        time.sleep(1.2)
        verified = self._check_grab(color)
        self.log("[Verify] %s %s" % (color, "已被抓走" if verified else "仍在停带点，判定失败"))
        self.bus.put("pick_done", color=color, ok=(ok and verified), source="arm")

    def _check_grab(self, color):
        """停带状态下看停带点：同色方块还在 => 没抓到。"""
        frame = self.frame
        if frame is None:
            return True
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = config.PICK_ZONE
        for d in blobs.detect(frame, roi=config.BLOB_ROI):
            if d["color"] != color:
                continue
            cx = (d["box"][0] + d["box"][2]) / 2 / w
            cy = (d["box"][1] + d["box"][3]) / 2 / h
            # 只要皮带区域里还有同色方块，就判定没抓到（避免夹爪把方块推走造成误判）
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return False
        return True

    # ---------------- 渲染 ----------------
    def _render(self, frame):
        if self.args.show_zone:
            self._draw_zone(frame)
        for tr in getattr(self, "tracks", []):
            color_mod.draw(frame, tr.box, tr.color, 1.0, "%s %.2f" % (tr.color.upper(), tr.score))
        if self.web:
            self.web.update_frame(frame)     # 网页控制台看带检测框的原始画面（640×480，编码便宜）
        self.sensors = self.arm.sensors()
        if self.panel is None:
            return
        snap = self.machine.snapshot()
        now = time.time()
        if now - getattr(self, "_overlay_ts", 0.0) > 0.25:
            self.panel.update_overlay(snap, {
                "fps": self.fps,
                "asr": self.asr_text,
                "reply": self.reply_text,
                "gesture": self.gesture_text,
                "intent": self.intent_info,
                "sensors": self.sensors,
                "dry_run": self.args.dry_run,
                "voice": bool(self.voice and self.voice.available),
                "web_port": self.args.web_port if self.web else 0,
            })
            self._overlay_ts = now
        view = self.panel.compose(frame)
        if self.args.headless:
            if time.time() - self._shot_ts > 2.0:
                self._shot_ts = time.time()
                cv2.imwrite(os.path.join(config.SHOT_DIR, "panel_%s.png" % time.strftime("%H%M%S")), view)
        else:
            first = not getattr(self, "_window_ready", False)
            if first:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                if self.args.fullscreen:
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            if not self.args.fullscreen:
                view = cv2.resize(view, (1280, 720), interpolation=cv2.INTER_AREA)
            cv2.imshow(WINDOW, view)
            if first:
                if not self.args.fullscreen:
                    cv2.resizeWindow(WINDOW, 1280, 720)
                self._window_ready = True

    def _draw_zone(self, frame):
        h, w = frame.shape[:2]
        z = config.PICK_ZONE
        cv2.rectangle(frame, (int(z[0] * w), int(z[1] * h)), (int(z[2] * w), int(z[3] * h)),
                      (0, 255, 255), 2)
        cv2.putText(frame, "PICK ZONE", (int(z[0] * w) + 6, int(z[1] * h) + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # ---------------- 收尾 ----------------
    def _safe(self, what, step):
        """收尾的每一步都可能失败，但哪一步都不能挡住后面的步骤。"""
        try:
            step()
        except Exception as exc:
            self.log("[App] 收尾时%s失败: %s" % (what, exc))

    def shutdown(self):
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self._stopping = True      # 抓取线程做完手上的动作就停，不再开始新的
        elapsed = time.time() - self.t_start
        self.log("=== 正在退出 === 运行 %.1fs, 处理 %d 帧, 平均 %.1f fps" % (
            elapsed, self.total_frames, self.total_frames / max(1e-6, elapsed)))
        self._safe("停带", lambda: self.arm.conveyor(False))
        if self.pick_thread and self.pick_thread.is_alive():
            # 别在机械臂动作做到一半时关串口：最多等它 10 秒；等不及再按一次 Ctrl+C 就不等了，后面的收尾照做
            self.log("等待机械臂做完手上的动作…")
            try:
                self.pick_thread.join(timeout=10.0)
            except KeyboardInterrupt:
                self.log("不再等待机械臂")
        if self.voice:
            self._safe("关闭语音服务", self.voice.stop)
        if getattr(self, "gesture_proc", None):
            self._safe("关闭手势进程", self._stop_deep_gesture)
        if getattr(self, "_ui_proc", None):
            self._safe("关闭原生前端窗口", self._ui_proc.terminate)
        if self.web:
            self._safe("关闭网页控制台", self.web.stop)
        self._safe("关闭串口", self.arm.close)
        cap = getattr(self, "cap", None)
        if hasattr(cap, "release"):
            self._safe("关闭数据源", cap.release)
        if not self.args.headless and self.panel is not None:
            self._safe("关闭窗口", cv2.destroyAllWindows)
        self.log("=== 已退出 ===")


class ImageSource:
    """把图片目录当成视频源循环播放（测试用）。"""

    def __init__(self, folder):
        self.files = sorted([os.path.join(folder, f) for f in os.listdir(folder)
                             if f.lower().endswith((".jpg", ".png", ".jpeg"))])
        if not self.files:
            raise RuntimeError("目录里没有图片: %s" % folder)
        self.i = 0

    def read(self):
        path = self.files[self.i % len(self.files)]
        self.i += 1
        img = cv2.imread(path)
        return (img is not None), img

    def release(self):
        pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true", help="不接硬件，模拟机械臂")
    p.add_argument("--source", choices=["camera", "video", "images"], default="camera")
    p.add_argument("--device", default="", help="摄像头设备，默认 /dev/deepCamera")
    p.add_argument("--path", default="", help="video/images 模式的路径")
    p.add_argument("--headless", action="store_true", help="不显示窗口，定时截图")
    p.add_argument("--no-voice", action="store_true")
    p.add_argument("--no-gesture", action="store_true")
    p.add_argument("--show-zone", action="store_true")
    p.add_argument("--demo", action="store_true", help="定时注入假目标，测试状态机/机械臂")
    p.add_argument("--seconds", type=float, default=0, help="运行时长（0=一直跑）")
    p.add_argument("--autostart", action="store_true", help="启动后自动开始分拣")
    p.add_argument("--fullscreen", action="store_true", help="全屏显示（默认 1280x720 窗口）")
    p.add_argument("--gpu", action="store_true", help="用 GPU 推理（默认 CPU，GPU 更吃内存）")
    p.add_argument("--web", action="store_true", default=True, help="启用前端界面服务（默认开启）")
    p.add_argument("--no-web", action="store_true", help="关闭前端服务")
    p.add_argument("--no-window", action="store_true", help="仅开后台服务，不在本机弹窗")
    p.add_argument("--panel", action="store_true", help="切回旧版 OpenCV 面板")
    p.add_argument("--web-port", type=int, default=8080, help="前端服务端口（默认 8080）")
    return p.parse_args()


if __name__ == "__main__":
    try:
        App(parse_args()).run()
    except KeyboardInterrupt:
        print("\nCtrl+C 退出")
        sys.exit(0)
