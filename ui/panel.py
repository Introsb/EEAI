# -*- coding: utf-8 -*-
"""
1920x1080 轻量级 Google Material 3 风格可视化面板

性能优化：
1. 静态模板（背景、圆角卡片、标题、色块徽章）仅在启动时绘制一次；
2. update_overlay() 带脏检查缓存，状态/文字无变化时直接跳过 PIL 重绘与拷贝；
3. compose() 复用预分配 BGR 缓冲，每帧仅做一次原地 cv2.resize 贴入画面，避免 6MB 帧拷贝。
"""
import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config

# Google Material Design 3 Light Palette
BG = (248, 249, 250)             # #F8F9FA
SURFACE = (255, 255, 255)        # #FFFFFF
SURFACE_ALT = (241, 243, 244)    # #F1F3F4
BORDER = (218, 220, 224)         # #DADCE0
DIVIDER = (232, 234, 237)        # #E8EAED
TEXT = (32, 33, 36)              # #202124
MUTED = (95, 99, 104)            # #5F6368
HINT = (128, 134, 139)           # #80868B

G_BLUE = (26, 115, 232)          # #1A73E8
G_BLUE_BG = (232, 240, 254)      # #E8F0FE
G_BLUE_TXT = (23, 78, 166)       # #174EA6
G_RED = (234, 67, 53)            # #EA4335
G_RED_BG = (252, 232, 230)       # #FCE8E6
G_RED_TXT = (197, 34, 31)        # #C5221F
G_YELLOW = (251, 188, 4)         # #FBBC04
G_YELLOW_BG = (254, 247, 224)    # #FEF7E0
G_YELLOW_TXT = (176, 96, 0)      # #B06000
G_GREEN = (52, 168, 83)          # #34A853
G_GREEN_BG = (230, 244, 234)     # #E6F4EA
G_GREEN_TXT = (19, 115, 51)      # #137333
G_PURPLE = (147, 52, 230)        # #9334E6
G_PURPLE_BG = (243, 232, 253)    # #F3E8FD

COLOR_META = {
    "red":    {"dot": G_RED,    "bg": G_RED_BG,    "site": "Site A"},
    "yellow": {"dot": G_YELLOW, "bg": G_YELLOW_BG, "site": "Site B"},
    "blue":   {"dot": G_BLUE,   "bg": G_BLUE_BG,   "site": "Site C"},
    "purple": {"dot": G_PURPLE, "bg": G_PURPLE_BG, "site": "Site D"},
}

STATE_META = {
    "IDLE":    (SURFACE_ALT, MUTED,        HINT),
    "RUNNING": (G_GREEN_BG,  G_GREEN_TXT,  G_GREEN),
    "PAUSED":  (G_YELLOW_BG, G_YELLOW_TXT, G_YELLOW),
    "ERROR":   (G_RED_BG,    G_RED_TXT,    G_RED),
}

NOTO_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
NOTO_MEDIUM = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
NOTO_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

VX, VY, VW, VH = 48, 120, 960, 720


def _rrect_fill(draw, box, radius, fill):
    x1, y1, x2, y2 = [int(v) for v in box]
    if x2 <= x1 or y2 <= y1:
        return
    r = max(0, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))
    if r == 0:
        draw.rectangle((x1, y1, x2, y2), fill=fill)
        return
    draw.rectangle((x1 + r, y1, x2 - r, y2), fill=fill)
    draw.rectangle((x1, y1 + r, x2, y2 - r), fill=fill)
    d = 2 * r
    draw.ellipse((x1, y1, x1 + d, y1 + d), fill=fill)
    draw.ellipse((x2 - d, y1, x2, y1 + d), fill=fill)
    draw.ellipse((x1, y2 - d, x1 + d, y2), fill=fill)
    draw.ellipse((x2 - d, y2 - d, x2, y2), fill=fill)


def _rrect(draw, box, radius=16, fill=SURFACE, outline=BORDER, width=1):
    """兼容 Pillow 7.0.0 的像素对齐圆角矩形。"""
    if hasattr(draw, "rounded_rectangle"):
        draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)
        return
    if outline is not None and width > 0:
        _rrect_fill(draw, box, radius, outline)
        x1, y1, x2, y2 = box
        _rrect_fill(draw, (x1 + width, y1 + width, x2 - width, y2 - width),
                    max(0, radius - width), fill)
    else:
        _rrect_fill(draw, box, radius, fill)


class Panel:
    def __init__(self):
        self.w, self.h = config.PANEL_W, config.PANEL_H
        self.font_cache = {}
        self.template = self._build_template()
        self.canvas = np.array(self.template)[:, :, ::-1].copy()
        self._view = self.canvas.copy()
        self._last_key = None
        self._canvas_ts = 0.0

    def _font(self, size, weight="regular"):
        key = (size, weight)
        if key not in self.font_cache:
            path = {
                "bold": NOTO_BOLD,
                "medium": NOTO_MEDIUM,
                "regular": NOTO_REGULAR,
            }.get(weight, NOTO_REGULAR)
            font = None
            if os.path.exists(path):
                try:
                    font = ImageFont.truetype(path, size, index=2)  # index=2: Noto Sans CJK SC
                except Exception:
                    font = None
            if font is None:
                try:
                    font = ImageFont.truetype(config.FONT_PATH, size)
                except Exception:
                    font = ImageFont.load_default()
            self.font_cache[key] = font
        return self.font_cache[key]

    def _text_w(self, font, s):
        if hasattr(font, "getlength"):
            return font.getlength(s)
        return font.getsize(s)[0]

    def _text(self, draw, xy, s, size=24, color=TEXT, weight="regular"):
        draw.text(xy, s, font=self._font(size, weight), fill=color)

    def _wrap(self, text, font, max_width):
        lines, line = [], ""
        for ch in text:
            if ch == "\n":
                lines.append(line)
                line = ""
                continue
            if self._text_w(font, line + ch) > max_width and line:
                lines.append(line)
                line = ch
            else:
                line += ch
        if line:
            lines.append(line)
        return lines

    def _google_dots(self, draw, x, y, r=7, gap=19):
        for i, col in enumerate((G_BLUE, G_RED, G_YELLOW, G_GREEN)):
            cx = x + i * gap
            draw.ellipse((cx - r, y - r, cx + r, y + r), fill=col)

    def _build_template(self):
        img = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(img)

        # 顶部纯白 App Bar
        d.rectangle((0, 0, self.w, 92), fill=SURFACE)
        d.line((0, 92, self.w, 92), fill=DIVIDER, width=1)
        self._google_dots(d, 56, 46, r=7, gap=19)
        self._text(d, (134, 21), "智能分拣系统", 32, TEXT, weight="bold")
        self._text(d, (342, 34), "Smart Sorting Console", 18, MUTED, weight="regular")

        # 左侧：摄像头画面卡片
        _rrect(d, (VX - 4, VY - 4, VX + VW + 4, VY + VH + 4),
               radius=18, fill=SURFACE, outline=BORDER, width=1)
        d.rectangle((VX, VY, VX + VW, VY + VH), fill=(17, 19, 24))

        # 右侧上部：2x2 四色统计卡片
        for i, c in enumerate(["red", "yellow", "blue", "purple"]):
            col, row = i % 2, i // 2
            x, y = 1040 + col * 424, 116 + row * 124
            meta = COLOR_META[c]
            _rrect(d, (x, y, x + 408, y + 108), radius=20, fill=SURFACE, outline=BORDER, width=1)
            _rrect(d, (x + 20, y + 24, x + 80, y + 84), radius=18, fill=meta["bg"], outline=None, width=0)
            d.ellipse((x + 38, y + 42, x + 62, y + 66), fill=meta["dot"])
            self._text(d, (x + 98, y + 23), config.COLOR_NAMES_CN[c] + "色方块", 22, TEXT, weight="medium")
            self._text(d, (x + 98, y + 58), meta["site"], 16, MUTED)

        # 右侧中部：运行状态卡片
        _rrect(d, (1040, 368, 1872, 512), radius=20, fill=SURFACE, outline=BORDER, width=1)
        self._text(d, (1066, 384), "运行状态", 18, MUTED, weight="medium")
        for i, label in enumerate(["传送带", "机械臂", "模式", "累计分拣"]):
            self._text(d, (1066 + i * 200, 422), label, 16, HINT)

        # 右侧：语音交互卡片
        _rrect(d, (1040, 528, 1872, 720), radius=20, fill=SURFACE, outline=BORDER, width=1)
        self._text(d, (1066, 544), "语音交互", 18, MUTED, weight="medium")
        self._google_dots(d, 1796, 556, r=4, gap=13)
        _rrect(d, (1064, 582, 1848, 638), radius=12, fill=G_BLUE_BG, outline=None, width=0)
        _rrect(d, (1064, 648, 1848, 704), radius=12, fill=SURFACE_ALT, outline=None, width=0)

        # 右侧下部：事件日志卡片
        _rrect(d, (1040, 736, 1872, 1024), radius=20, fill=SURFACE, outline=BORDER, width=1)
        self._text(d, (1066, 752), "事件日志", 18, MUTED, weight="medium")

        # 左侧下部：硬件感知卡片
        _rrect(d, (44, 862, 1012, 1024), radius=20, fill=SURFACE, outline=BORDER, width=1)
        self._text(d, (70, 878), "硬件感知", 18, MUTED, weight="medium")
        for i, label in enumerate(["手势识别", "激光测距", "环境温湿度", "串口通信"]):
            self._text(d, (70 + i * 234, 916), label, 16, HINT)

        # 底部快捷键提示
        self._text(d, (48, 1040),
                   "Space 说话  ·  S 开始  ·  P 暂停  ·  R 继续  ·  X 停止  ·  1 单次  ·  ESC 退出",
                   17, MUTED)
        return img

    def update_overlay(self, snap, extra=None):
        """按需刷新动态文字层（带脏检查，无变化直接跳过）。"""
        extra = extra or {}
        state = snap.get("state", "IDLE")
        state_cn = snap.get("state_cn", state)
        counts = snap.get("counts", {})
        c_tuple = tuple(int(counts.get(c, 0)) for c in ("red", "yellow", "blue", "purple"))
        fps_i = int(round(extra.get("fps", 0)))
        asr = extra.get("asr") or "按住空格说话，或在网页控制台操作"
        reply = extra.get("reply") or "待命中"
        logs = tuple(snap.get("logs", [])[-6:])
        sensors = extra.get("sensors") or {}
        s_key = (
            bool(sensors.get("connect")),
            int(sensors.get("rangeLaser", 0) or 0),
            round(float(sensors.get("temp", 0) or 0), 1),
            int(round(float(sensors.get("humi", 0) or 0))),
        )
        gesture = extra.get("gesture") or "未触发"
        dry_run = bool(extra.get("dry_run"))
        web_port = extra.get("web_port", 0)

        key = (state, state_cn, c_tuple, bool(snap.get("arm_busy")),
               bool(snap.get("single_mode")), int(snap.get("total", 0)),
               fps_i, asr, reply, logs, s_key, gesture, dry_run, web_port)
        if key == self._last_key:
            return
        self._last_key = key

        img = self.template.copy()
        d = ImageDraw.Draw(img)

        # 顶部右侧 Chips: Web / FPS / 状态胶囊
        if web_port:
            _rrect(d, (1326, 26, 1484, 66), radius=20, fill=G_BLUE_BG, outline=None, width=0)
            self._text(d, (1350, 35), "Web :%d" % web_port, 18, G_BLUE_TXT, weight="medium")

        _rrect(d, (1500, 26, 1630, 66), radius=20, fill=SURFACE_ALT, outline=None, width=0)
        self._text(d, (1522, 35), "FPS %d" % fps_i, 18, MUTED, weight="medium")

        st_bg, st_txt, st_dot = STATE_META.get(state, STATE_META["IDLE"])
        _rrect(d, (1646, 22, 1872, 70), radius=24, fill=st_bg, outline=None, width=0)
        d.ellipse((1672, 40, 1684, 52), fill=st_dot)
        self._text(d, (1700, 30), state_cn, 24, st_txt, weight="bold")

        # 四色大字统计（右对齐）
        num_font = self._font(48, "bold")
        for i, c in enumerate(("red", "yellow", "blue", "purple")):
            col, row = i % 2, i // 2
            x, y = 1040 + col * 424, 116 + row * 124
            num = str(c_tuple[i])
            nw = self._text_w(num_font, num)
            d.text((x + 382 - nw, y + 22), num, font=num_font, fill=TEXT)

        # 运行状态 4 项
        vals = [
            ("运行中" if state == "RUNNING" else "已停止", G_GREEN_TXT if state == "RUNNING" else MUTED),
            ("执行中" if snap.get("arm_busy") else "空闲", G_YELLOW_TXT if snap.get("arm_busy") else MUTED),
            ("单次模式" if snap.get("single_mode") else "连续模式", G_BLUE_TXT if snap.get("single_mode") else TEXT),
            ("%d 个" % int(snap.get("total", 0)), TEXT),
        ]
        for i, (v, col) in enumerate(vals):
            self._text(d, (1066 + i * 200, 452), v, 26, col, weight="bold")

        # 语音交互气泡
        vfont = self._font(19, "regular")
        asr_lines = self._wrap("识别：" + asr, vfont, 752)[:1]
        if asr_lines:
            self._text(d, (1082, 597), asr_lines[0], 19, G_BLUE_TXT, weight="medium")
        rep_lines = self._wrap("回复：" + reply, vfont, 752)[:1]
        if rep_lines:
            self._text(d, (1082, 663), rep_lines[0], 19, TEXT)

        # 事件日志
        if logs:
            for i, line in enumerate(logs):
                is_last = (i == len(logs) - 1)
                ly = 794 + i * 36
                d.ellipse((1068, ly + 9, 1076, ly + 17), fill=G_BLUE if is_last else BORDER)
                self._text(d, (1090, ly), line[:48], 18,
                           TEXT if is_last else MUTED,
                           weight="medium" if is_last else "regular")
        else:
            self._text(d, (1068, 798), "暂无事件记录", 18, HINT)

        # 硬件感知 4 项
        g_col = G_GREEN_TXT if gesture.startswith(("one", "ok")) else MUTED
        self._text(d, (70, 950), gesture, 26, g_col, weight="bold")
        self._text(d, (304, 950), "%d mm" % s_key[1], 26, TEXT, weight="bold")
        self._text(d, (538, 950), "%.1f°C / %d%%" % (s_key[2], s_key[3]), 26, TEXT, weight="bold")
        if dry_run:
            lbl, col = "模拟模式", G_YELLOW_TXT
        elif s_key[0]:
            lbl, col = "已连接", G_GREEN_TXT
        else:
            lbl, col = "未连接", G_RED_TXT
        self._text(d, (772, 950), lbl, 26, col, weight="bold")

        # 底部右侧状态
        arm_str = "机械臂：执行中" if snap.get("arm_busy") else "机械臂：空闲"
        self._text(d, (1716, 1040), arm_str, 17, MUTED)

        self.canvas = np.array(img)[:, :, ::-1].copy()
        np.copyto(self._view, self.canvas)
        self._canvas_ts = time.time()

    def compose(self, frame):
        """每帧零拷贝复用画布，仅原地 resize 贴入摄像头画面。"""
        if frame is not None:
            cv2.resize(frame, (VW, VH), dst=self._view[VY:VY + VH, VX:VX + VW],
                       interpolation=cv2.INTER_LINEAR)
        return self._view

    def render(self, frame, snap, extra=None):
        """兼容 tests/test_panel.py 的一次性离屏渲染接口。"""
        self.update_overlay(snap, extra)
        return self.compose(frame).copy()
