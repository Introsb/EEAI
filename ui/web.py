# -*- coding: utf-8 -*-
"""
零依赖轻量级 Google 风格 Web 控制台服务（Python 标准库 ThreadingHTTPServer）

设计要点：
- 无第三方依赖（不装 Flask/FastAPI/Node），内存开销约 1~2 MB；
- 无人观看视频流时 0% 额外编码 CPU（仅在 /api/stream 有客户端连接时按 ~12fps 编码 JPEG）；
- 透传新版仓储环境传感器（温湿度/光照/CO2/TVOC/音量/激光/毫米波）与语音意图链；
- 本地离线托管 ui/fonts/ 下的 Google Sans Flex 字体（严格文件名白名单）；
- 所有写操作均经过严格指令白名单校验，安全写入 app.bus / 控制接口；
- 支持独立运行预览：python3 ui/web.py --demo --port 8080
"""
import argparse
import json
import os
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

UI_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(UI_DIR, "static")
FONTS_DIR = os.path.join(UI_DIR, "fonts")

ALLOWED_FONTS = {
    "GoogleSansFlex-Regular.ttf": "font/ttf",
    "GoogleSansFlex-Bold.ttf": "font/ttf",
}
ASSET_MIMES = {
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
}
ALLOWED_CMDS = {"start", "pause", "resume", "stop", "single", "query"}
ALLOWED_COLORS = {"red", "yellow", "blue", "purple", "green"}


def _placeholder_jpeg(text="Waiting for camera..."):
    img = np.full((480, 640, 3), (24, 26, 30), dtype=np.uint8)
    cv2.putText(img, text, (165, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (180, 188, 198), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return buf.tobytes() if ok else b""


class _ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class WebPanel:
    def __init__(self, app, host="0.0.0.0", port=8080, jpeg_quality=75, stream_fps=12.0):
        self.app = app
        self.host = host
        self.port = int(port)
        self.jpeg_quality = int(jpeg_quality)
        self.min_interval = 1.0 / max(1.0, float(stream_fps))

        self._lock = threading.Lock()
        self._frame = None
        self._frame_seq = 0
        self._jpg_cache = None
        self._jpg_seq = -1
        self._jpg_ts = 0.0
        self._stream_clients = 0
        self._placeholder = _placeholder_jpeg()

        self._server = None
        self._thread = None
        self._running = False

    @property
    def running(self):
        """端口没起来（被占用等）时为 False，app 据此决定面板上要不要显示网页端口。"""
        return self._running

    def start(self):
        if self._running:
            return
        panel = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                # 静音常规 HTTP 访问日志，避免刷屏 app.log
                return

            def _send_bytes(self, code, data, ctype, cache="no-store"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", cache)
                self.end_headers()
                self.wfile.write(data)

            def _send_json(self, code, obj):
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self._send_bytes(code, raw, "application/json; charset=utf-8")

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    index_path = os.path.join(STATIC_DIR, "index.html")
                    try:
                        with open(index_path, "rb") as f:
                            data = f.read()
                        self._send_bytes(200, data, "text/html; charset=utf-8")
                    except OSError:
                        self._send_json(404, {"ok": False, "error": "index.html not found"})
                    return

                if path.startswith("/assets/"):
                    rel = path[len("/assets/"):]
                    if not rel or "/" in rel or "\\" in rel or ".." in rel:
                        self._send_json(404, {"ok": False, "error": "asset not found"})
                        return
                    ext = os.path.splitext(rel)[1].lower()
                    ctype = ASSET_MIMES.get(ext)
                    if not ctype:
                        self._send_json(404, {"ok": False, "error": "unsupported asset"})
                        return
                    fpath = os.path.join(STATIC_DIR, "assets", rel)
                    try:
                        with open(fpath, "rb") as f:
                            data = f.read()
                        self._send_bytes(200, data, ctype, cache="public, max-age=31536000, immutable")
                    except OSError:
                        self._send_json(404, {"ok": False, "error": "asset missing"})
                    return

                if path.startswith("/fonts/"):
                    fname = path[len("/fonts/"):]
                    ctype = ALLOWED_FONTS.get(fname)
                    if not ctype:
                        self._send_json(404, {"ok": False, "error": "font not found"})
                        return
                    fpath = os.path.join(FONTS_DIR, fname)
                    try:
                        with open(fpath, "rb") as f:
                            data = f.read()
                        self._send_bytes(200, data, ctype, cache="public, max-age=86400")
                    except OSError:
                        self._send_json(404, {"ok": False, "error": "font file missing"})
                    return

                if path == "/api/state":
                    self._send_json(200, panel.get_state())
                    return

                if path == "/api/snap":
                    jpg = panel.get_jpeg(force=True)
                    self._send_bytes(200, jpg, "image/jpeg")
                    return

                if path == "/api/stream":
                    self._serve_stream()
                    return

                if path == "/api/gesture_frame":
                    # 第二摄像头（手势）的预览帧，由 gesture_worker 写文件
                    try:
                        with open("/tmp/gesture_frame.jpg", "rb") as f:
                            data = f.read()
                        self._send_bytes(200, data, "image/jpeg")
                    except OSError:
                        self._send_json(404, {"ok": False, "error": "no gesture frame"})
                    return

                self._send_json(404, {"ok": False, "error": "not found"})

            def _serve_stream(self):
                self.send_response(200)
                self.send_header("Connection", "close")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.end_headers()

                with panel._lock:
                    panel._stream_clients += 1
                last_seq = -1
                try:
                    while panel._running:
                        jpg, seq = panel.get_jpeg_with_seq()
                        if seq == last_seq and seq > 0:
                            time.sleep(0.04)
                            continue
                        last_seq = seq
                        part = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                            + jpg + b"\r\n"
                        )
                        self.wfile.write(part)
                        self.wfile.flush()
                        time.sleep(panel.min_interval)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with panel._lock:
                        panel._stream_clients = max(0, panel._stream_clients - 1)

            def do_POST(self):
                path = self.path.split("?", 1)[0]
                if path != "/api/cmd":
                    self._send_json(404, {"ok": False, "error": "not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "invalid content-length"})
                    return
                if length <= 0 or length > 4096:
                    self._send_json(400, {"ok": False, "error": "invalid payload size"})
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except Exception:
                    self._send_json(400, {"ok": False, "error": "invalid json"})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"ok": False, "error": "json object required"})
                    return

                ok, msg = panel.dispatch_cmd(body)
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})

        try:
            self._server = _ReusableServer((self.host, self.port), Handler)
        except OSError as exc:
            if hasattr(self.app, "log"):
                self.app.log("[Web] 端口 %d 启动失败（%s），已跳过 Web 控制台" % (self.port, exc))
            return
        self._running = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        if hasattr(self.app, "log"):
            self.app.log("[Web] 控制台已启动: http://0.0.0.0:%d" % self.port)

    def stop(self):
        self._running = False
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None

    def update_frame(self, frame):
        """零拷贝保存最新帧引用；仅当有客户端观看时才允许编码。"""
        if frame is None:
            return
        with self._lock:
            self._frame = frame
            self._frame_seq += 1

    def get_jpeg_with_seq(self):
        now = time.time()
        with self._lock:
            frame = self._frame
            seq = self._frame_seq
            if self._jpg_cache is not None and (seq == self._jpg_seq or now - self._jpg_ts < self.min_interval):
                return self._jpg_cache, self._jpg_seq
            snap_frame = frame.copy() if frame is not None else None

        if snap_frame is None:
            return self._placeholder, 0
        ok, buf = cv2.imencode(".jpg", snap_frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return self._placeholder, 0
        jpg = buf.tobytes()
        with self._lock:
            self._jpg_cache = jpg
            self._jpg_seq = seq
            self._jpg_ts = time.time()
        return jpg, seq

    def get_jpeg(self, force=False):
        if force:
            with self._lock:
                snap_frame = self._frame.copy() if self._frame is not None else None
            if snap_frame is None:
                return self._placeholder
            ok, buf = cv2.imencode(".jpg", snap_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            return buf.tobytes() if ok else self._placeholder
        jpg, _ = self.get_jpeg_with_seq()
        return jpg

    def get_state(self):
        app = self.app
        snap = app.machine.snapshot()
        try:
            import config
            vision_mode = getattr(config, "VISION_MODE", "hsv")
        except Exception:
            vision_mode = "hsv"
        with self._lock:
            clients = self._stream_clients

        raw_intent = getattr(app, "intent_info", None)
        intent = None
        if isinstance(raw_intent, (tuple, list)) and raw_intent:
            padded = tuple(raw_intent) + ("", None)
            intent = {
                "name": padded[0] or "",
                "via": padded[1] or "",
                "color": padded[2],
            }

        voice_obj = getattr(app, "voice", None)
        voice_ready = bool(voice_obj and getattr(voice_obj, "available", False))

        snap.update({
            "fps": round(float(getattr(app, "fps", 0.0)), 1),
            "asr": getattr(app, "asr_text", "") or "",
            "reply": getattr(app, "reply_text", "") or "",
            "intent": intent,
            "voice_ready": voice_ready,
            "auto_resume": bool(getattr(app.machine, "auto_resume", False)),
            "gesture": getattr(app, "gesture_text", "") or "",
            "sensors": getattr(app, "sensors", None) or {},
            "dry_run": bool(getattr(getattr(app, "args", None), "dry_run", False)),
            "vision_mode": vision_mode,
            "det_count": int(getattr(app, "det_count", 0)),
            "web_clients": clients,
            "ts": time.time(),
        })
        return snap

    def dispatch_cmd(self, body):
        cmd = str(body.get("cmd", "")).strip().lower()
        app = self.app
        if cmd in ALLOWED_CMDS:
            app.bus.put("cmd", name=cmd, source="web")
            return True, "已下发指令: " + cmd

        if cmd == "pick":
            color = str(body.get("color", "")).strip().lower()
            if color not in ALLOWED_COLORS:
                return False, "无效颜色: " + color
            app.bus.put("cmd", name="pick", color=color, source="web")
            return True, "已请求抓取 " + color

        if cmd == "belt":
            on = bool(body.get("on", False))
            if hasattr(app, "arm"):
                app.arm.conveyor(on)
                if hasattr(app, "log"):
                    app.log("[Web] 传送带 %s" % ("开启" if on else "停止"))
                return True, "传送带已" + ("开启" if on else "停止")
            return False, "机械臂/传送带控制器不可用"

        if cmd == "calib":
            if hasattr(app, "_calib_dump"):
                app._calib_dump()
                return True, "已执行色块标定，结果写入日志"
            return False, "标定功能不可用"

        if cmd == "snap":
            try:
                import config
                os.makedirs(config.SHOT_DIR, exist_ok=True)
                with self._lock:
                    fr = self._frame.copy() if self._frame is not None else None
                if fr is not None:
                    out = os.path.join(config.SHOT_DIR, "web_snap_%s.jpg" % time.strftime("%H%M%S"))
                    cv2.imwrite(out, fr)
                    if hasattr(app, "log"):
                        app.log("[Web] 已保存截图: " + os.path.basename(out))
                    return True, "已保存截图 " + os.path.basename(out)
            except Exception as exc:
                return False, "保存失败: " + str(exc)
            return False, "当前无可用画面"

        return False, "不支持的指令: " + cmd


def _run_demo(port):
    """独立模拟预览模式（不连接硬件，不干扰正在运行的实机 app.py）。"""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from bus import EventBus
    from state import SortingMachine

    class _DemoArgs:
        dry_run = True

    class _DemoArm:
        def conveyor(self, on):
            pass

    class _DemoVoice:
        available = True

    class _DemoApp:
        def __init__(self):
            self.args = _DemoArgs()
            self.bus = EventBus()
            self.machine = SortingMachine()
            self.arm = _DemoArm()
            self.voice = _DemoVoice()
            self.fps = 28.5
            self.asr_text = "开始分拣红色的方块"
            self.intent_info = ("start", "llm", None)
            self.reply_text = "好的，开始分拣（演示模式）"
            self.gesture_text = "ok 95%"
            self.sensors = {
                "connect": True,
                "temp": 25.8,
                "humi": 46,
                "illume": 418,
                "co2": 512,
                "tvoc": 0.12,
                "adcMic": 36,
                "rangeLaser": 132,
                "rangeRadar": 48,
            }
            self.det_count = 1

        def log(self, text):
            print(text, flush=True)

        def _calib_dump(self):
            self.machine.log("[Calib] 演示模式色块标定完成")

    app = _DemoApp()
    app.machine.log("演示模式启动（独立 Web 预览）")
    web = WebPanel(app, port=port)
    web.start()

    colors_bgr = {
        "red": (53, 67, 234),
        "yellow": (4, 188, 251),
        "blue": (232, 115, 26),
        "purple": (230, 52, 147),
    }
    x_pos = 80
    cur_color = "red"
    try:
        while True:
            for ev in app.bus.drain():
                if ev.get("type") == "cmd":
                    app.intent_info = (ev.get("name", ""), "local", ev.get("color"))
                acts = app.machine.handle(ev)
                for a in acts:
                    if a.get("kind") == "say":
                        app.reply_text = a.get("text", "")
                    elif a.get("kind") == "pick":
                        c = a.get("color", "red")
                        threading.Timer(1.2, lambda col=c: app.bus.put("pick_done", color=col, ok=True)).start()

            frame = np.full((480, 640, 3), (30, 34, 42), dtype=np.uint8)
            cv2.rectangle(frame, (0, 140), (640, 340), (50, 55, 66), -1)
            cv2.rectangle(frame, (150, 110), (420, 370), (4, 188, 251), 2)
            cv2.putText(frame, "PICK ZONE", (158, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (4, 188, 251), 2)
            if app.machine.state.value == "RUNNING" and not app.machine.arm_busy:
                x_pos += 8
                if x_pos > 310:
                    app.bus.put("cube", color=cur_color)
                    x_pos = 80
                    cur_color = random.choice(list(colors_bgr))
            bgr = colors_bgr[cur_color]
            cv2.rectangle(frame, (x_pos - 36, 204), (x_pos + 36, 276), bgr, -1)
            cv2.rectangle(frame, (x_pos - 36, 204), (x_pos + 36, 276), (255, 255, 255), 2)
            cv2.putText(frame, cur_color.upper(), (x_pos - 32, 194),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            web.update_frame(frame)
            time.sleep(0.08)
    except KeyboardInterrupt:
        web.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--demo", action="store_true")
    args = p.parse_args()
    if args.demo:
        _run_demo(args.port)
    else:
        print("请使用 --demo 独立预览；实机运行时由 app.py --web 启动。")
