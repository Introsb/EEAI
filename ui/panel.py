# -*- coding: utf-8 -*-
"""
1920x1080 轻量级 Google Material Design 3 Pro 原生可视化面板（高清字体 + 低内存版）

优化：
1. 字体清晰度：提高字号与对比度，中文优先使用 NotoSansCJK Medium/Bold（比细体 OTF 清晰得多），
   数字与英文标签使用 Google Sans Flex Bold；
2. 内存占用：字号收敛到 6 个共享档位大幅减少 FreeType 实例；去掉冗余 self.canvas，
   update_overlay 直接 cv2.cvtColor 原地写入预分配 self._view，compose 零拷贝原地 resize。
"""
import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config

# High-Contrast Google Material Design 3 Light Palette
BG = (244, 246, 249)             # #F4F6F9
SURFACE = (255, 255, 255)        # #FFFFFF
SURFACE_2 = (248, 249, 250)      # #F8F9FA
SURFACE_ALT = (236, 240, 245)    # #ECF0F5
BORDER = (214, 220, 226)         # #D6DCE2
DIVIDER = (226, 231, 236)        # #E2E7EC
TEXT = (17, 19, 24)              # #111318 高对比深黑
MUTED = (68, 72, 78)             # #44484E 清晰深灰
HINT = (95, 99, 104)             # #5F6368 次级灰

G_BLUE = (26, 115, 232)          # #1A73E8
G_BLUE_B = (66, 133, 244)        # #4285F4
G_BLUE_BG = (232, 240, 254)      # #E8F0FE
G_BLUE_TXT = (20, 70, 156)       # #14469C
G_RED = (234, 67, 53)            # #EA4335
G_RED_BG = (252, 232, 230)       # #FCE8E6
G_RED_TXT = (186, 28, 25)        # #BA1C19
G_YELLOW = (251, 188, 4)         # #FBBC04
G_YELLOW_BG = (254, 247, 224)    # #FEF7E0
G_YELLOW_TXT = (160, 86, 0)      # #A05600
G_GREEN = (52, 168, 83)          # #34A853
G_GREEN_BG = (230, 244, 234)     # #E6F4EA
G_GREEN_TXT = (15, 106, 46)      # #0F6A2E
G_PURPLE = (147, 52, 230)        # #9334E6
G_PURPLE_BG = (243, 232, 253)    # #F3E8FD
G_TEAL = (0, 172, 193)           # #00ACC1
G_TEAL_BG = (228, 247, 251)      # #E4F7FB
G_TEAL_TXT = (0, 110, 118)       # #006E76

COLORS_5 = ("red", "yellow", "blue", "purple", "green")
COLOR_META = {
    "red":    {"dot": G_RED,    "bg": G_RED_BG,    "site": "Site A"},
    "yellow": {"dot": G_YELLOW, "bg": G_YELLOW_BG, "site": "Site B"},
    "blue":   {"dot": G_BLUE,   "bg": G_BLUE_BG,   "site": "Site C"},
    "purple": {"dot": G_PURPLE, "bg": G_PURPLE_BG, "site": "Site D"},
    "green":  {"dot": G_GREEN,  "bg": G_GREEN_BG,  "site": "Desk"},
}
# 5色等高行列表区域（Google Analytics / Drive 经典环形图 + 右侧等宽明细行）
LEGEND_X, LEGEND_Y, LEGEND_W, LEGEND_H, LEGEND_GAP = 1272, 150, 592, 38, 5

STATE_META = {
    "IDLE":    (SURFACE_ALT, MUTED,        HINT),
    "RUNNING": (G_GREEN_BG,  G_GREEN_TXT,  G_GREEN),
    "PAUSED":  (G_YELLOW_BG, G_YELLOW_TXT, G_YELLOW),
    "ERROR":   (G_RED_BG,    G_RED_TXT,    G_RED),
}

INTENT_CN = {
    "start": "开始分拣", "pause": "暂停分拣", "resume": "继续分拣", "stop": "停止分拣",
    "query": "查询数量", "single": "单次分拣", "pick": "抓取方块", "chat": "自由对话",
}
INTENT_VIA = {"llm": "DeepSeek", "local": "本地关键词"}

ENV_SPEC = (
    ("LUX", "光照强度", "illume", "lx", 1000.0, G_YELLOW),
    ("CO2", "CO2 浓度", "co2", "ppm", 1500.0, G_GREEN),
    ("TVC", "TVOC", "tvoc", "mg/m³", 50.0, G_TEAL),
    ("MIC", "环境音量", "adcMic", "", 4096.0, G_PURPLE),
    ("LAS", "激光测距", "rangeLaser", "mm", 400.0, G_BLUE),
    ("RAD", "毫米波", "rangeRadar", "cm", 200.0, G_RED),
)

FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
GS_REG = os.path.join(FONTS_DIR, "GoogleSansFlex-Regular.ttf")
GS_BOLD = os.path.join(FONTS_DIR, "GoogleSansFlex-Bold.ttf")
NS_BOLD = os.path.join(FONTS_DIR, "NotoSansSC-Bold.otf")
SYS_NOTO_MED = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
SYS_NOTO_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

VX, VY, VW, VH = 48, 110, 956, 696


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


def _is_ascii(s):
    try:
        s.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


class Panel:
    def __init__(self):
        self.w, self.h = config.PANEL_W, config.PANEL_H
        self.font_cache = {}
        self.template = self._build_template()
        self._view = np.empty((self.h, self.w, 3), dtype=np.uint8)
        cv2.cvtColor(np.asarray(self.template), cv2.COLOR_RGB2BGR, dst=self._view)
        self._last_key = None
        self._canvas_ts = 0.0

    def _load_font(self, path, size, index=0):
        if not os.path.exists(path):
            return None
        try:
            return ImageFont.truetype(path, size, index=index)
        except Exception:
            return None

    def _font(self, size, weight="medium", latin=False):
        """将字号收敛到少量共享档位，既清晰又省 FreeType 内存。"""
        bold = (weight == "bold")
        key = (size, bold, bool(latin))
        if key not in self.font_cache:
            f = None
            if latin:
                f = self._load_font(GS_BOLD if bold else GS_REG, size)
            if f is None:
                # 优先系统 NotoSansCJK Medium/Bold（TrueType 轮廓在 1080p 下比细体 OTF 更锐利）
                f = self._load_font(SYS_NOTO_BOLD if bold else SYS_NOTO_MED, size, index=2)
            if f is None:
                f = self._load_font(NS_BOLD, size)
            if f is None:
                f = self._load_font(config.FONT_PATH, size)
            if f is None:
                f = ImageFont.load_default()
            self.font_cache[key] = f
        return self.font_cache[key]

    def _tw(self, font, s):
        return font.getlength(s) if hasattr(font, "getlength") else font.getsize(s)[0]

    def _text(self, draw, xy, s, size=18, color=TEXT, weight="medium", latin=None):
        if latin is None:
            latin = _is_ascii(s)
        draw.text(xy, s, font=self._font(size, weight, latin=latin), fill=color)

    def _clip(self, text, size, max_w, weight="medium"):
        font = self._font(size, weight, latin=_is_ascii(text))
        if self._tw(font, text) <= max_w:
            return text
        out = ""
        for ch in text:
            if self._tw(font, out + ch + "…") > max_w:
                return out + "…"
            out += ch
        return out

    def _dots(self, draw, x, y, r=6, gap=16):
        for i, col in enumerate((G_BLUE_B, G_RED, G_YELLOW, G_GREEN)):
            cx = x + i * gap
            draw.ellipse((cx - r, y - r, cx + r, y + r), fill=col)

    def _build_template(self):
        img = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(img)

        # 顶部 4px Google 四色流光条
        seg = self.w // 4
        for i, col in enumerate((G_BLUE_B, G_RED, G_YELLOW, G_GREEN)):
            d.rectangle((i * seg, 0, (i + 1) * seg, 4), fill=col)

        # 顶部纯白 App Bar (y=4..84)
        d.rectangle((0, 4, self.w, 84), fill=SURFACE)
        d.line((0, 84, self.w, 84), fill=DIVIDER, width=1)
        _rrect(d, (36, 22, 118, 66), radius=14, fill=SURFACE_ALT, outline=None, width=0)
        self._dots(d, 53, 44, r=5, gap=16)
        self._text(d, (132, 20), "智能仓储物流分拣系统", 30, TEXT, weight="bold")
        d.line((454, 28, 454, 60), fill=DIVIDER, width=2)
        self._text(d, (470, 32), "Smart Sorting · AI Vision & Robotics", 18, MUTED, weight="medium", latin=True)

        # 左侧：摄像头卡片
        _rrect(d, (36, 98, 1016, 818), radius=20, fill=SURFACE, outline=BORDER, width=1)
        d.rectangle((VX, VY, VX + VW, VY + VH), fill=(15, 17, 21))

        # 左侧下部：仓储环境监测卡片 (y=832..1032)
        _rrect(d, (36, 832, 1016, 1032), radius=20, fill=SURFACE, outline=BORDER, width=1)
        self._text(d, (56, 844), "仓储环境监测", 20, TEXT, weight="bold")

        _rrect(d, (56, 882, 294, 948), radius=14, fill=SURFACE_2, outline=DIVIDER, width=1)
        _rrect(d, (66, 896, 104, 934), radius=10, fill=G_RED_BG, outline=None, width=0)
        d.ellipse((79, 909, 91, 921), fill=G_RED)
        self._text(d, (114, 886), "温度", 15, MUTED, weight="medium")

        _rrect(d, (56, 956, 294, 1020), radius=14, fill=SURFACE_2, outline=DIVIDER, width=1)
        _rrect(d, (66, 968, 104, 1006), radius=10, fill=G_BLUE_BG, outline=None, width=0)
        d.ellipse((79, 981, 91, 993), fill=G_BLUE)
        self._text(d, (114, 960), "湿度", 15, MUTED, weight="medium")

        for i, (code, label, _, _, _, _) in enumerate(ENV_SPEC):
            col, row = i % 3, i // 3
            x = 310 + col * 232
            y = 882 + row * 71
            _rrect(d, (x, y, x + 220, y + 63), radius=12, fill=SURFACE_2, outline=DIVIDER, width=1)
            self._text(d, (x + 12, y + 5), label, 15, MUTED, weight="medium")
            self._text(d, (x + 174, y + 7), code, 14, HINT, weight="bold", latin=True)

        # 右侧上部：分拣统计卡片 (y=98..374) — 5色环形图 + 5等高占比明细行
        _rrect(d, (1036, 98, 1884, 374), radius=20, fill=SURFACE, outline=BORDER, width=1)
        self._text(d, (1060, 112), "分拣统计", 20, TEXT, weight="bold")
        for i, c in enumerate(COLORS_5):
            self._draw_color_row_base(d, i, c, highlight=False)

        # 右侧：执行状态 4 格卡片 (y=388..496)
        _rrect(d, (1036, 388, 1884, 496), radius=20, fill=SURFACE, outline=BORDER, width=1)
        for i, lbl in enumerate(("传送带", "机械臂", "分拣模式", "手势识别")):
            x = 1054 + i * 206
            _rrect(d, (x, 404, x + 194, 480), radius=14, fill=SURFACE_2, outline=DIVIDER, width=1)
            self._text(d, (x + 14, 412), lbl, 15, MUTED, weight="medium")

        # 右侧：语音语义交互卡片 (y=510..738)
        _rrect(d, (1036, 510, 1884, 738), radius=20, fill=SURFACE, outline=BORDER, width=1)
        self._text(d, (1060, 522), "语音语义交互", 20, TEXT, weight="bold")
        self._dots(d, 1808, 536, r=4, gap=13)
        _rrect(d, (1056, 560, 1864, 610), radius=12, fill=G_BLUE_BG, outline=None, width=0)
        self._text(d, (1072, 574), "识别", 16, G_BLUE_TXT, weight="bold")
        _rrect(d, (1056, 618, 1864, 668), radius=12, fill=SURFACE_2, outline=DIVIDER, width=1)
        self._text(d, (1072, 632), "意图", 16, MUTED, weight="bold")
        _rrect(d, (1056, 676, 1864, 726), radius=12, fill=SURFACE_ALT, outline=None, width=0)
        self._text(d, (1072, 690), "回复", 16, MUTED, weight="bold")

        # 右侧下部：事件日志卡片 (y=752..1032)
        _rrect(d, (1036, 752, 1884, 1032), radius=20, fill=SURFACE, outline=BORDER, width=1)
        self._text(d, (1060, 764), "事件日志", 20, TEXT, weight="bold")

        # 底部快捷键提示
        self._text(d, (42, 1042),
                   "Space 按住说话   ·   S 开始   ·   P 暂停   ·   R 继续   ·   X 停止   ·   1 单次   ·   C 播报   ·   ESC 退出",
                   18, MUTED, weight="medium")
        return img

    def _draw_color_row_base(self, d, idx, c, highlight=False):
        x = LEGEND_X
        y = LEGEND_Y + idx * (LEGEND_H + LEGEND_GAP)
        w, h = LEGEND_W, LEGEND_H
        meta = COLOR_META[c]
        _rrect(d, (x, y, x + w, y + h), radius=10,
               fill=meta["bg"] if highlight else SURFACE_2,
               outline=meta["dot"] if highlight else DIVIDER,
               width=2 if highlight else 1)
        # 左侧色点
        cy = y + h // 2
        d.ellipse((x + 14, cy - 6, x + 26, cy + 6), fill=meta["dot"])
        # 颜色名
        self._text(d, (x + 38, y + 7), config.COLOR_NAMES_CN.get(c, c) + "色方块", 18, TEXT, weight="bold")
        # 料仓标签胶囊
        _rrect(d, (x + 132, y + 8, x + 206, y + h - 8), radius=11,
               fill=SURFACE if highlight else SURFACE_ALT, outline=None, width=0)
        sf = self._font(14, "bold", latin=True)
        sw = self._tw(sf, meta["site"])
        d.text((x + 169 - sw / 2, y + 10), meta["site"], font=sf, fill=MUTED)

    def _draw_donut(self, d, cx, cy, r_out, r_in, counts):
        box = (cx - r_out, cy - r_out, cx + r_out, cy + r_out)
        d.ellipse(box, fill=SURFACE_ALT)
        total = sum(counts)
        if total > 0:
            cols = (G_RED, G_YELLOW, G_BLUE, G_PURPLE, G_GREEN)
            start = -90.0
            for n, col in zip(counts, cols):
                if n <= 0:
                    continue
                span = 360.0 * n / total
                d.pieslice(box, start, start + span, fill=col)
                start += span
        d.ellipse((cx - r_in, cy - r_in, cx + r_in, cy + r_in), fill=SURFACE)
        tot_s = str(total)
        tf = self._font(40, "bold", latin=True)
        tw = self._tw(tf, tot_s)
        d.text((cx - tw / 2, cy - 32), tot_s, font=tf, fill=TEXT)
        lf = self._font(15, "medium")
        lw = self._tw(lf, "累计分拣")
        d.text((cx - lw / 2, cy + 16), "累计分拣", font=lf, fill=MUTED)

    def _draw_pipeline_pills(self, d, running, busy, pending_color):
        nodes = [
            ("视觉", True, G_BLUE_BG, G_BLUE_TXT, G_BLUE),
            ("传送带", running and not busy, G_GREEN_BG, G_GREEN_TXT, G_GREEN),
            ("机械臂", busy, G_YELLOW_BG, G_YELLOW_TXT, G_YELLOW),
            (COLOR_META[pending_color]["site"] if pending_color in COLOR_META else "料仓",
             bool(pending_color), G_BLUE_BG, G_BLUE_TXT, G_BLUE),
        ]
        x = 950
        for i, (lbl, active, bg, fg, dot) in enumerate(nodes):
            w = 100
            _rrect(d, (x, 26, x + w, 62), radius=18,
                   fill=bg if active else SURFACE_2,
                   outline=dot if active else DIVIDER, width=1)
            d.ellipse((x + 12, 40, x + 20, 48), fill=dot if active else HINT)
            self._text(d, (x + 28, 33), lbl, 16, fg if active else MUTED, weight="bold")
            if i < len(nodes) - 1:
                d.line((x + w + 4, 44, x + w + 18, 44), fill=G_BLUE_B if running else BORDER, width=2)
            x += w + 22

    def update_overlay(self, snap, extra=None):
        """带脏检查的动态层刷新：无状态变化时直接跳过，原地转 BGR 零多余拷贝。"""
        extra = extra or {}
        state = snap.get("state", "IDLE")
        state_cn = snap.get("state_cn", state)
        counts = snap.get("counts", {})
        c_tuple = tuple(int(counts.get(c, 0)) for c in COLORS_5)
        arm_busy = bool(snap.get("arm_busy"))
        single_mode = bool(snap.get("single_mode"))
        pending = snap.get("pending_color")
        fps_i = int(round(extra.get("fps", 0)))
        asr = extra.get("asr") or "按住空格说话，或按快捷键控制"
        reply = extra.get("reply") or "系统待命中"
        voice_ok = bool(extra.get("voice", False))
        raw_intent = extra.get("intent")
        intent = tuple(raw_intent)[:3] if isinstance(raw_intent, (tuple, list)) and raw_intent else None
        logs = tuple(snap.get("logs", [])[-6:])
        sensors = extra.get("sensors") or {}
        s_key = (
            bool(sensors.get("connect")),
            round(float(sensors.get("temp", 0) or 0), 1),
            int(round(float(sensors.get("humi", 0) or 0))),
            int(round(float(sensors.get("illume", 0) or 0))),
            int(round(float(sensors.get("co2", 0) or 0))),
            round(float(sensors.get("tvoc", 0) or 0), 2),
            int(round(float(sensors.get("adcMic", 0) or 0))),
            int(round(float(sensors.get("rangeLaser", 0) or 0))),
            int(round(float(sensors.get("rangeRadar", 0) or 0))),
        )
        gesture = extra.get("gesture") or "未触发"
        dry_run = bool(extra.get("dry_run"))
        web_port = int(extra.get("web_port", 0) or 0)

        key = (state, state_cn, c_tuple, arm_busy, single_mode, pending, fps_i,
               asr, reply, voice_ok, intent, logs, s_key, gesture, dry_run, web_port)
        if key == self._last_key:
            return
        self._last_key = key

        img = self.template.copy()
        d = ImageDraw.Draw(img)

        # 顶部右侧：数字孪生链路 + FPS + 状态胶囊
        self._draw_pipeline_pills(d, state == "RUNNING", arm_busy, pending)

        _rrect(d, (1516, 26, 1632, 62), radius=18, fill=SURFACE_ALT, outline=None, width=0)
        self._text(d, (1534, 34), "FPS %d" % fps_i, 18, TEXT, weight="bold", latin=True)

        st_bg, st_txt, st_dot = STATE_META.get(state, STATE_META["IDLE"])
        _rrect(d, (1648, 22, 1884, 66), radius=22, fill=st_bg, outline=None, width=0)
        d.ellipse((1672, 38, 1684, 50), fill=st_dot)
        self._text(d, (1698, 28), state_cn, 24, st_txt, weight="bold")

        # 左侧下部：仓储环境传感器
        if dry_run:
            u_bg, u_fg, u_dot, u_lbl = G_YELLOW_BG, G_YELLOW_TXT, G_YELLOW, "模拟模式"
        elif s_key[0]:
            u_bg, u_fg, u_dot, u_lbl = G_GREEN_BG, G_GREEN_TXT, G_GREEN, "串口已连接"
        else:
            u_bg, u_fg, u_dot, u_lbl = G_RED_BG, G_RED_TXT, G_RED, "串口未连接"
        _rrect(d, (860, 842, 998, 874), radius=16, fill=u_bg, outline=None, width=0)
        d.ellipse((874, 854, 882, 862), fill=u_dot)
        self._text(d, (890, 847), u_lbl, 15, u_fg, weight="bold")

        self._text(d, (114, 910), "%.1f °C" % s_key[1], 26, TEXT, weight="bold", latin=True)
        self._text(d, (114, 982), "%d %%RH" % s_key[2], 26, TEXT, weight="bold", latin=True)

        env_vals = (s_key[3], s_key[4], s_key[5], s_key[6], s_key[7], s_key[8])
        for i, (_, _, _, unit, vmax, bar_col) in enumerate(ENV_SPEC):
            col, row = i % 3, i // 3
            x = 310 + col * 232
            y = 882 + row * 71
            val = env_vals[i]
            txt = ("%.2f %s" % (val, unit)) if isinstance(val, float) else ("%d %s" % (val, unit)).strip()
            self._text(d, (x + 12, y + 25), txt, 21, TEXT, weight="bold")
            bx1, by1, bx2, by2 = x + 12, y + 53, x + 208, y + 57
            d.rectangle((bx1, by1, bx2, by2), fill=SURFACE_ALT)
            ratio = max(0.0, min(1.0, float(val) / vmax))
            if ratio > 0.01:
                d.rectangle((bx1, by1, bx1 + int((bx2 - bx1) * ratio), by2), fill=bar_col)

        # 右侧上部：5色环形图 + 5等高占比明细行
        self._draw_donut(d, 1152, 255, 86, 56, c_tuple)
        p_txt = ("目标: %s" % config.COLOR_NAMES_CN.get(pending, pending)) if pending else ("机械臂动作中" if arm_busy else "空闲待命")
        self._text(d, (1740, 114), p_txt, 16, G_BLUE_TXT if pending else MUTED, weight="bold")

        total_c = sum(c_tuple)
        num_font = self._font(24, "bold", latin=True)
        for i, c in enumerate(COLORS_5):
            x = LEGEND_X
            y = LEGEND_Y + i * (LEGEND_H + LEGEND_GAP)
            if pending == c:
                self._draw_color_row_base(d, i, c, highlight=True)
            # 占比进度条
            bx1, bx2 = x + 224, x + 510
            by1, by2 = y + 15, y + 23
            _rrect_fill(d, (bx1, by1, bx2, by2), 4, SURFACE_ALT)
            n = c_tuple[i]
            if total_c > 0 and n > 0:
                bw = max(8, int((bx2 - bx1) * n / float(total_c)))
                _rrect_fill(d, (bx1, by1, bx1 + bw, by2), 4, COLOR_META[c]["dot"])
            # 右对齐计数
            num = str(n)
            nw = self._tw(num_font, num)
            d.text((x + LEGEND_W - 18 - nw, y + 5), num, font=num_font, fill=TEXT)

        # 执行状态 4 格
        st_vals = (
            ("运行中" if state == "RUNNING" else "已停止", G_GREEN_TXT if state == "RUNNING" else MUTED),
            ("抓取中" if arm_busy else "空闲", G_YELLOW_TXT if arm_busy else MUTED),
            ("单次模式" if single_mode else "连续模式", G_BLUE_TXT if single_mode else TEXT),
            (self._clip(gesture, 22, 166, "bold"),
             G_GREEN_TXT if gesture.startswith(("one", "ok")) else MUTED),
        )
        for i, (v, col) in enumerate(st_vals):
            x = 1054 + i * 206
            self._text(d, (x + 14, 440), v, 22, col, weight="bold")

        # 语音语义交互
        v_bg, v_fg, v_lbl = (G_BLUE_BG, G_BLUE_TXT, "语音就绪") if voice_ok else (SURFACE_ALT, MUTED, "语音关闭")
        _rrect(d, (1678, 520, 1784, 550), radius=15, fill=v_bg, outline=None, width=0)
        self._text(d, (1696, 525), v_lbl, 15, v_fg, weight="bold")

        self._text(d, (1126, 572), self._clip(asr, 20, 718, "bold"), 20, G_BLUE_TXT, weight="bold")
        if intent and intent[0]:
            iname = intent[0]
            ivia = intent[1] if len(intent) > 1 else ""
            icol = intent[2] if len(intent) > 2 else None
            ilabel = INTENT_CN.get(iname, iname)
            if iname == "pick" and icol in config.COLOR_NAMES_CN:
                ilabel = "抓取%s色方块" % config.COLOR_NAMES_CN[icol]
            self._text(d, (1126, 630), ilabel, 20, TEXT, weight="bold")
            tag_x = int(1126 + self._tw(self._font(20, "bold"), ilabel) + 12)
            self._text(d, (tag_x, 635), str(iname).upper(), 15, HINT, weight="bold", latin=True)
            via_lbl = INTENT_VIA.get(ivia, ivia) or "指令"
            via_bg = G_TEAL_BG if ivia == "llm" else SURFACE_ALT
            via_fg = G_TEAL_TXT if ivia == "llm" else MUTED
            _rrect(d, (1736, 628, 1852, 658), radius=15, fill=via_bg, outline=None, width=0)
            vw = self._tw(self._font(15, "bold"), via_lbl)
            self._text(d, (1794 - vw / 2, 633), via_lbl, 15, via_fg, weight="bold")
        else:
            self._text(d, (1126, 630), "等待语义指令", 20, HINT, weight="medium")
        self._text(d, (1126, 688), self._clip(reply, 20, 718, "medium"), 20, TEXT, weight="medium")

        # 事件日志时间线
        if logs:
            x_dot = 1066
            y0, pitch = 804, 35
            if len(logs) > 1:
                d.line((x_dot, y0 + 10, x_dot, y0 + (len(logs) - 1) * pitch + 10), fill=DIVIDER, width=2)
            for i, line in enumerate(logs):
                is_last = (i == len(logs) - 1)
                ly = y0 + i * pitch
                d.ellipse((x_dot - 4, ly + 7, x_dot + 4, ly + 15), fill=G_BLUE if is_last else BORDER)
                head, _, tail = line.partition("  ")
                if len(head) == 8 and head[2] == ":" and tail:
                    self._text(d, (1082, ly + 2), head, 15, HINT, weight="bold", latin=True)
                    self._text(d, (1166, ly), self._clip(tail, 19, 696, "bold" if is_last else "medium"),
                               19, TEXT if is_last else MUTED, weight="bold" if is_last else "medium")
                else:
                    self._text(d, (1082, ly), self._clip(line, 19, 780, "medium"), 19, TEXT if is_last else MUTED)
        else:
            self._text(d, (1062, 808), "暂无事件记录", 18, HINT, weight="medium")

        # 底部右侧状态
        right_hint = ("Web :%d  ·  " % web_port if web_port else "") + ("机械臂：执行中" if arm_busy else "机械臂：空闲")
        rw = self._tw(self._font(16, "medium"), right_hint)
        self._text(d, (1878 - rw, 1042), right_hint, 16, MUTED, weight="medium")

        # 直接原地 RGB -> BGR 写入 _view，省去 6MB canvas 与 12MB 临时切片拷贝
        cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR, dst=self._view)
        self._canvas_ts = time.time()

    def compose(self, frame):
        """零拷贝复用预分配画布，仅原地 resize 贴入摄像头画面并绘制四角取景框。"""
        if frame is not None:
            roi = self._view[VY:VY + VH, VX:VX + VW]
            cv2.resize(frame, (VW, VH), dst=roi, interpolation=cv2.INTER_LINEAR)
            L, T, M = 22, 3, 12
            cv2.line(roi, (M, M), (M + L, M), (244, 133, 66), T)
            cv2.line(roi, (M, M), (M, M + L), (244, 133, 66), T)
            cv2.line(roi, (VW - M, M), (VW - M - L, M), (53, 67, 234), T)
            cv2.line(roi, (VW - M, M), (VW - M, M + L), (53, 67, 234), T)
            cv2.line(roi, (M, VH - M), (M + L, VH - M), (4, 188, 251), T)
            cv2.line(roi, (M, VH - M), (M, VH - M - L), (4, 188, 251), T)
            cv2.line(roi, (VW - M, VH - M), (VW - M - L, VH - M), (83, 168, 52), T)
            cv2.line(roi, (VW - M, VH - M), (VW - M, VH - M - L), (83, 168, 52), T)
        return self._view

    def render(self, frame, snap, extra=None):
        """兼容 tests/test_panel.py 的一次性离屏渲染接口。"""
        self.update_overlay(snap, extra)
        return self.compose(frame).copy()
