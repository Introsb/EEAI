# -*- coding: utf-8 -*-
"""
智能分拣系统 - 主程序

用法：
  sudo python3 app.py                 # 真实硬件 + 摄像头
  sudo python3 app.py --dry-run       # 不接硬件，模拟机械臂/传送带
  sudo python3 app.py --headless --seconds 20   # 无窗口跑测试，截图保存
  sudo python3 app.py --source video --path demo.mp4
"""
import argparse
import json
import os
import random
import sys
import threading
import time

# 自愈：如果 cv2 是空壳（没带 PYTHONPATH 启动），带正确环境重新执行自己
try:
    import cv2 as _cv2
except Exception:
    _cv2 = None
if _cv2 is None or not hasattr(_cv2, "VideoCapture"):
    _env = os.environ.copy()
    _env["PYTHONPATH"] = "/usr/local/lib/python3.8/site-packages:" + _env.get("PYTHONPATH", "")
    _env["LD_LIBRARY_PATH"] = "/usr/local/lib:" + _env.get("LD_LIBRARY_PATH", "")
    os.execve(sys.executable, [sys.executable] + sys.argv, _env)

import cv2
import numpy as np

import config
from bus import EventBus
from control.arm import ArmController
from state import SortingMachine
from ui.panel import Panel
from vision import color as color_mod
from vision.detector import Detector
from vision.gesture import GestureRecognizer, GestureVoter
from vision.tracker import IoUTracker, iou
from vision import blobs


class App:
    def __init__(self, args):
        self.args = args
        self.bus = EventBus()
        self.machine = SortingMachine()
        self.machine.log_fn = self.log
        self.panel = Panel()
        self.tracker = IoUTracker()
        self.arm = ArmController(dry_run=args.dry_run, logger=self.log)
        self.detector = None
        self.gesture = None
        self.voter = GestureVoter()
        self.voice = None
        self.running = True
        self.frame = None
        self.fps = 0.0
        self.asr_text = ""
        self.reply_text = ""
        self.gesture_text = ""
        self.sensors = {}
        self.last_pick = 0.0
        self.pick_thread = None
        self.det_count = 0
        self.disagree = 0
        self.total_frames = 0
        self.last_pick_done = 0.0
        self._verify_at = 0.0
        self._verify_color = None
        self.tune_stop = False
        self._last_cy = {}
        self._tune_measure_at = 0.0
        self.t_start = time.time()
        self._shot_ts = 0.0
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
        self.log("=== 智能分拣系统启动 ===")
        self.log("模式: %s | 数据源: %s" % ("dry-run" if self.args.dry_run else "实机", self.args.source))
        self.detector = None
        if config.VISION_MODE in ("model", "hybrid"):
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
            self.gesture = GestureRecognizer(logger=self.log)
        self.arm.connect()
        if self.arm.connected:
            self.log("机械臂初始化到观察位 photoTrans")
            self.arm.conveyor(False)
            self.arm.arm("photoTrans")
            self.log("观察位就绪")
        if not self.args.no_voice:
            from voice.asr_tts import VoiceService
            self.voice = VoiceService(self.bus, self.machine.snapshot, logger=self.log)
            self.voice.start()
        self.cap = self._open_source()
        self.log("数据源已打开: %s" % self.args.source)
        if self.args.autostart:
            self.bus.put("cmd", name="start", source="boot")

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
        self.setup()
        t0 = time.time()
        frames = 0
        fps_t0 = time.time()
        last_demo = 0.0
        idx = 0
        t_read = t_vision = t_render = t_other = 0.0
        n_prof = 0
        while self.running:
            t_frame = time.time()
            _t0 = time.time()
            ok, frame = self._read()
            t_read += time.time() - _t0
            if not ok or frame is None:
                self.log("视频源读取结束")
                break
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
            t_vision += time.time() - _t1

            self._gesture_step(frame, idx)
            self._auto_recover()
            self._poll_cmd()
            self._pump_events()

            if self.args.demo and time.time() - last_demo > 4.0 and self.machine.state.value == "RUNNING":
                last_demo = time.time()
                c = random.choice(list(self.machine.counts))
                self.bus.put("cube", color=c, source="demo")

            _t2 = time.time()
            self._render(frame)
            t_render += time.time() - _t2
            t_other += time.time() - t_frame
            n_prof += 1
            if n_prof % 5 == 0:
                self.log("[Prof] read=%.0f vision=%.0f render=%.0f other=%.0f total=%.0fms" % (
                    t_read / 5 * 1000, t_vision / 5 * 1000, t_render / 5 * 1000,
                    t_other / 5 * 1000, (t_read + t_vision + t_render + t_other) / 5 * 1000))
                t_read = t_vision = t_render = t_other = 0.0

            if self.args.demo:
                pass
            if not self.args.headless:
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

        self.shutdown()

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

    def _gesture_step(self, frame, idx):
        if not self.gesture or not self.gesture.available:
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
        """抓取失败后自动恢复，避免一个失败卡死整条线。"""
        if self.machine.state.value == "ERROR" and self.machine.error_at:
            if time.time() - self.machine.error_at > 3.0:
                self.log("[AutoRecover] 失败 3s，自动继续分拣")
                self.machine.error_at = 0.0
                self.bus.put("cmd", name="start", source="auto")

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
            if ev["type"] == "chat":
                self.reply_text = ev.get("reply", "")
                continue
            actions = self.machine.handle(ev)
            for act in actions:
                self._exec(act)

    def _exec(self, act):
        kind = act.get("kind")
        if kind == "conveyor":
            self.arm.conveyor(act["on"])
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
        site = config.COLOR_TO_SITE[color]
        grab = "grapTransA"
        self.log("抓取序列: %s -> %s -> photoTrans(观察位)" % (grab, site))
        time.sleep(1.0)   # 停带后等方块稳定再落爪
        dx = getattr(self, "_pick_dx", 0.0)
        if self.arm.uart is not None and abs(dx) > 0.005:
            custom = self.arm.grab_actions_for(dx)
            self.arm.uart.setArmActions(custom)
            time.sleep(0.1)
            ok = True
            # 等动作组结束
            t0 = time.time()
            while self.arm.busy() and time.time() - t0 < config.ARM_TIMEOUT:
                time.sleep(0.05)
        else:
            ok = self.arm.arm(grab)
        if ok:
            self.arm.lift()          # 多关节位姿抬升（不是单关节旋转）
            ok = self.arm.arm(site)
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
        snap = self.machine.snapshot()
        self.sensors = self.arm.sensors()
        now = time.time()
        if now - getattr(self, "_overlay_ts", 0.0) > 0.25:
            self.panel.update_overlay(snap, {
                "fps": self.fps,
                "asr": self.asr_text,
                "reply": self.reply_text,
                "gesture": self.gesture_text,
                "sensors": self.sensors,
                "dry_run": self.args.dry_run,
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
                cv2.namedWindow("Smart Sorting", cv2.WINDOW_NORMAL)
                if self.args.fullscreen:
                    cv2.setWindowProperty("Smart Sorting", cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN)
            if not self.args.fullscreen:
                view = cv2.resize(view, (1280, 720), interpolation=cv2.INTER_AREA)
            cv2.imshow("Smart Sorting", view)
            if first and not self.args.fullscreen:
                cv2.resizeWindow("Smart Sorting", 1280, 720)
                self._window_ready = True

    def _draw_zone(self, frame):
        h, w = frame.shape[:2]
        z = config.PICK_ZONE
        cv2.rectangle(frame, (int(z[0] * w), int(z[1] * h)), (int(z[2] * w), int(z[3] * h)),
                      (0, 255, 255), 2)
        cv2.putText(frame, "PICK ZONE", (int(z[0] * w) + 6, int(z[1] * h) + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # ---------------- 收尾 ----------------
    def shutdown(self):
        elapsed = time.time() - self.t_start
        self.log("=== 正在退出 === 运行 %.1fs, 处理 %d 帧, 平均 %.1f fps" % (
            elapsed, self.total_frames, self.total_frames / max(1e-6, elapsed)))
        try:
            self.arm.conveyor(False)
        except Exception:
            pass
        if self.voice:
            self.voice.stop()
        self.arm.close()
        if hasattr(self.cap, "release"):
            self.cap.release()
        if not self.args.headless:
            cv2.destroyAllWindows()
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
    return p.parse_args()


if __name__ == "__main__":
    try:
        App(parse_args()).run()
    except KeyboardInterrupt:
        print("\nCtrl+C 退出")
        sys.exit(0)
