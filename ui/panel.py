# -*- coding: utf-8 -*-
"""
1920x1080 工业监控风格可视化面板（深色底 + 橙色主强调 + 青色次强调）

布局（三栏）：左 —— 仓储环境（温湿度 + 其它传感器读数）
              中 —— 摄像头画面（原始分辨率）+ 运行状态
              右 —— 语音交互（识别 → 意图 → 回复）/ 分拣统计 / 事件日志

绘制分三层，每帧只贴摄像头画面，其余只在启动时或状态变化时重画：
1. 模板的几何图形按 2 倍超采样绘制后整体缩小，边线、斜角和角标因此带抗锯齿；
2. 静态文字按原尺寸画在模板上；
3. 动态层在状态变化时画在模板副本上（文字、分段条、圆点），带脏检查。

字体（随项目自带，见 ui/fonts/）：英文和数字用 Google Sans Flex，中文用 Noto Sans SC——
Google Sans Flex 没有中文字形。两种字体按字符自动切换、按基线对齐，中英混排不会一高一低。
"""
import math
import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config

# ---- 配色 ----
BG = (23, 24, 26)                 # #17181A 画面底色
PANEL = (32, 33, 35)              # #202123 面板
PANEL_2 = (44, 45, 47)            # 面板内的嵌入式色块
FRAME = (70, 66, 63)              # 外框线
HAIR = (69, 69, 69)               # #454545 面板边线、分隔线
RULE = (59, 55, 52)               # #3B3736 列表分隔线、未点亮的分段
WHITE = (251, 245, 238)           # #FBF5EE 暖白：标题、数值
GRAY = (178, 174, 173)            # #B2AEAD 标签
DIM = (128, 125, 124)             # 未激活的值
ORANGE = (247, 154, 111)          # #F79A6F 主强调
ORANGE_T = (226, 158, 122)        # 深底上的强调色文字
TEAL = (168, 223, 206)            # #A8DFCE 次强调：正常 / 已连接
FAULT = (255, 96, 72)             # 只用于异常和未连接
INK = (45, 25, 10)                # 强调色块上的文字

# 页眉右侧的状态标牌
STATE_META = {
    "IDLE":    {"fill": PANEL_2, "ring": None,  "dot": GRAY,   "text": GRAY,   "en": "IDLE"},
    "RUNNING": {"fill": ORANGE,  "ring": None,  "dot": INK,    "text": INK,    "en": "RUNNING"},
    "PAUSED":  {"fill": PANEL,   "ring": ORANGE, "dot": ORANGE, "text": ORANGE, "en": "PAUSED"},
    "ERROR":   {"fill": FAULT,   "ring": None,  "dot": WHITE,  "text": WHITE,  "en": "FAULT"},
}
VISION_LABEL = {"hsv": "HSV 色块检测", "model": "模型检测", "hybrid": "融合检测"}

# ---- 字体：随项目自带，不依赖板子上装了什么 ----
# 每一项是候选路径：先用项目自带的，找不到时才退回板子上可能存在的系统字体。
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
LATIN_FONTS = {
    "regular": (os.path.join(FONT_DIR, "GoogleSansFlex-Regular.ttf"),),
    "bold": (os.path.join(FONT_DIR, "GoogleSansFlex-Bold.ttf"),),
}
CJK_FONTS = {
    "regular": (os.path.join(FONT_DIR, "NotoSansSC-Regular.otf"),
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    "bold": (os.path.join(FONT_DIR, "NotoSansSC-Bold.otf"),
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
}
# 交给英文字体的码位，即 Google Sans Flex 实际覆盖的范围：ASCII、拉丁一区和扩展 A（去掉它缺的几小段），
# 以及它有的标点和上下标。其余字符一律交给中文字体——汉字、全角标点，还有 → ① ℃ 这类符号和 ǒ ǔ 这类拼音字母，
# 英文字体里没有，交过去只会画出缺字方框。
LATIN_COVER = (
    (0x0021, 0x017E),                             # ASCII、拉丁一区、拉丁扩展 A
    (0x2013, 0x2014), (0x2018, 0x201A), (0x201C, 0x201E), (0x2022, 0x2022), (0x2026, 0x2026),   # – — ‘ ’ “ ” • …
    (0x2070, 0x2070), (0x2074, 0x2079), (0x2080, 0x2089),     # 上下标：⁰ ⁴-⁹ ₀-₉
    (0x2212, 0x2212), (0x2248, 0x2248), (0x2260, 0x2260), (0x2264, 0x2265),   # − ≈ ≠ ≤ ≥
)
LATIN_LACKS = (                                  # 上面第一段里英文字体没有的
    (0x0108, 0x0109), (0x0114, 0x0115), (0x011C, 0x011D), (0x0124, 0x0125), (0x012C, 0x012D),
    (0x0134, 0x0135), (0x0138, 0x0138), (0x0149, 0x014B), (0x014E, 0x014F), (0x015C, 0x015D),
    (0x0166, 0x0167),
)

# ---- 三栏布局 ----
RULE_Y = 138                                # 页眉下方的横线
BODY_Y, BODY_B = 158, 1012                  # 内容区上下边界
GAP = 16
LX, LW = 48, 464                            # 左栏：仓储环境
MX, MW = LX + LW + GAP, 648                 # 中栏
RX = MX + MW + GAP                          # 右栏（右边缘与页眉内容一起对齐到 1872）
RW = 1872 - RX
CAP_H = 40                                  # 摄像头面板顶部的标题条高度
VX, VY, VW, VH = MX + 4, BODY_Y + CAP_H + 4, MW - 8, (MW - 8) * 3 // 4   # 摄像头画面 640x480（原始分辨率）
STATUS_Y = VY + VH + 8                      # 摄像头画面下方的分隔线，下面是运行状态
# 运行状态：三列两行，每项上面是标签、下面是值
STATUS_COL_W = (MW - 48) // 3
STATUS_ITEM_Y, STATUS_ROW_DY = STATUS_Y + 96, 126
# 右栏自上而下：语音交互 / 分拣统计 / 事件日志
VOICE_Y, VOICE_H = BODY_Y, 330
COUNTS_Y, COUNTS_H = VOICE_Y + VOICE_H + GAP, 172
LOGS_Y = COUNTS_Y + COUNTS_H + GAP          # 一直到 BODY_B
TAG = (1760, 62, 1864, 132)                 # 页眉右侧的状态标牌
COUNT_COL_W = (RW - 48) // 4                # 分拣统计：四种颜色排成四列
SEG_N, SEG_W, SEG_GAP = 10, 9, 4            # 分拣统计的分段条

# 语音交互卡片的三行 (中文标签, 英文标签, 内容行数, 左侧强调色)，每行左边是标签、右边是内容
VOICE_ROWS = (("识别", "ASR", 2, ORANGE), ("意图", "INTENT", 1, TEAL), ("回复", "REPLY", 2, TEAL))
VOICE_TX = RX + 160                         # 内容列的左端
VOICE_LH = 36                               # 内容的行距（24px 字）
INTENT_CN = {"start": "开始分拣", "pause": "暂停分拣", "resume": "继续分拣", "stop": "停止分拣",
             "query": "查询数量", "single": "单次分拣", "pick": "抓取方块", "chat": "自由对话"}
INTENT_VIA = {"llm": "DeepSeek", "local": "本地关键词"}   # 意图来源：大模型，或 Key 不可用时的本地关键词
LOG_N, LOG_PITCH = 8, 30                    # 事件日志：显示条数、行距

# 仓储环境的读数列表 (等宽代号, 标签, sensors 里的键, 单位)，单位与实验箱自带面板一致
ENV_X1, ENV_X2 = LX + 24, LX + LW - 24      # 卡片内容的左右边界
ENV_MID = LX + LW // 2                      # 温湿度块中间的分隔线
ENV_ROW_Y, ENV_ROW_H = 346, 92
ENV_ROWS = (
    ("LUX", "光照强度", "illume", "lx"),
    ("CO2", "CO2 浓度", "co2", "ppm"),
    ("TVC", "TVOC 浓度", "tvoc", "mg/m³"),
    ("MIC", "环境音量", "adcMic", ""),
    ("LAS", "激光测距", "rangeLaser", "mm"),
    ("RAD", "毫米波测距", "rangeRadar", "cm"),
)
STATUS_LABELS = ("传送带", "机械臂", "模式", "累计分拣", "手势识别", "串口通信")


def _load(paths, size):
    """按顺序尝试加载候选字体：.ttc 优先取简体中文面（index=2），单面字体文件直接加载。"""
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        for index in (2, None):
            try:
                return ImageFont.truetype(path, size) if index is None else \
                    ImageFont.truetype(path, size, index=index)
            except Exception:
                continue
    return None


def _num(v):
    """传感器读数转成 float；缺失、非数值或 NaN / 无穷一律按 0 处理。"""
    try:
        v = float(v or 0)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) else 0.0


def _in(o, ranges):
    return any(a <= o <= b for a, b in ranges)


def _is_cjk(ch):
    o = ord(ch)
    return o > 0x20 and (not _in(o, LATIN_COVER) or _in(o, LATIN_LACKS))   # 空格、换行等空白始终归英文字体


def _runs(s):
    """把字符串切成“中文 / 英文”连续段，返回 [(该段文字, 是否中文)]，两段各用各的字体。"""
    runs = []
    for ch in s:
        cjk = _is_cjk(ch)
        if runs and runs[-1][1] == cjk:
            runs[-1][0] += ch
        else:
            runs.append([ch, cjk])
    return [(text, cjk) for text, cjk in runs]


_NO_BREAK = "，。、；：！？）」』”’…"        # 这些标点不另起一行，紧跟在前一个字后面


def _tokens(s):
    """折行的单位：汉字一字一个，连续的西文（单词、数字）一个，后面的空格并入前一个单位。"""
    toks = []                                # 每个单位是 [文字, 是否中文]
    for ch in s:
        if ch.isspace():
            if toks:
                toks[-1][0] += ch
            continue
        if toks and (ch in _NO_BREAK or
                     (not _is_cjk(ch) and not toks[-1][1] and not toks[-1][0].endswith(" "))):
            toks[-1][0] += ch          # 标点紧跟前一个字；西文接在上一个西文单词后面
        else:
            toks.append([ch, _is_cjk(ch)])
    return [tok for tok, _cjk in toks]


class _Pen:
    """在 s 倍画布上作画的笔：矩形按“右/下边界不含”换算，线宽同步放大；
    整层缩小后，边线、斜角和角标都带抗锯齿。"""

    def __init__(self, draw, s):
        self.d = draw
        self.s = s

    def _pt(self, x, y):
        s = self.s
        return int(round(x * s)), int(round(y * s))

    def rect(self, box, fill=None, outline=None, width=1):
        s = self.s
        x1, y1, x2, y2 = [int(round(v * s)) for v in box]
        self.d.rectangle((x1, y1, x2 - 1, y2 - 1), fill=fill, outline=outline, width=width * s)

    def line(self, xy, fill, width=1):
        x1, y1 = self._pt(xy[0], xy[1])
        x2, y2 = self._pt(xy[2], xy[3])
        self.d.line((x1, y1, x2, y2), fill=fill, width=width * self.s)

    def polyline(self, pts, fill, width=1):
        self.d.line([self._pt(x, y) for x, y in pts], fill=fill, width=width * self.s)

    def poly(self, pts, fill):
        self.d.polygon([self._pt(x, y) for x, y in pts], fill=fill)


class Panel:
    def __init__(self):
        self.w, self.h = config.PANEL_W, config.PANEL_H
        self.font_cache = {}
        self.template = self._build_template()
        self.canvas = np.array(self.template)[:, :, ::-1].copy()
        self._view = self.canvas.copy()
        self._last_key = None
        self._canvas_ts = 0.0
        self._dot = self._circle_mask(5)              # 实心圆点的遮罩
        self._ring = self._circle_mask(6, ring=2)     # 空心圆环的遮罩

    # ---------------- 字体与文字 ----------------
    def _font(self, size, weight="regular", cjk=True):
        """取字体对象：cjk=True 是中文字体，否则是英文和数字用的拉丁字体。"""
        key = (size, weight, cjk)
        if key not in self.font_cache:
            table = CJK_FONTS if cjk else LATIN_FONTS
            font = _load(table.get(weight, table["regular"]), size)
            if font is None:   # 项目自带的字体文件被删了：中文退回实验箱字体，拉丁退回中文字体
                font = _load((config.FONT_PATH,), size) if cjk else self._font(size, weight, True)
            self.font_cache[key] = font or ImageFont.load_default()
        return self.font_cache[key]

    def _text_w(self, font, s):
        if hasattr(font, "getlength"):
            return font.getlength(s)
        return font.getsize(s)[0]

    def _w(self, s, size, weight="regular"):
        """按实际会用到的字体量出字符串宽度（中英混排时逐段累加）。"""
        return sum(self._text_w(self._font(size, weight, cjk), run) for run, cjk in _runs(s))

    @staticmethod
    def _ascent(font):
        m = getattr(font, "getmetrics", None)
        return m()[0] if m else 0

    def _base(self, y, size, weight="regular"):
        """行框顶 y 对应的基线：行框按中文字体度量，和版面上的其它坐标一致。"""
        return y + self._ascent(self._font(size, weight, True))

    def _text(self, draw, xy, s, size=24, color=WHITE, weight="regular"):
        """在行框顶为 xy[1] 的位置画一行字；拉丁字符自动对到同一条基线上。"""
        x, base = xy[0], self._base(xy[1], size, weight)
        for run, cjk in _runs(s):
            font = self._font(size, weight, cjk)
            draw.text((int(x), int(base - self._ascent(font))), run, font=font, fill=color)
            x += self._text_w(font, run)

    def _track(self, draw, x, base, s, size=13, color=GRAY, tracking=3):
        """在基线 base 上画字距加宽的英文小标签（Pillow 没有 letter-spacing，逐字绘制），返回右端 x。"""
        font = self._font(size, "regular", cjk=False)
        top = int(base - self._ascent(font))
        for ch in s:
            draw.text((int(x), top), ch, font=font, fill=color)
            x += self._text_w(font, ch) + tracking
        return int(x - tracking)

    def _track_r(self, draw, right, base, s, size=13, color=GRAY, tracking=3):
        """右对齐的字距加宽英文小标签。"""
        font = self._font(size, "regular", cjk=False)
        width = sum(self._text_w(font, ch) for ch in s) + tracking * (len(s) - 1)
        return self._track(draw, int(right - width), base, s, size, color, tracking)

    def _label(self, draw, xy, cn, en, color=GRAY, size=14):
        """小标签：中文 + 字距加宽的英文，两者基线对齐。返回右端 x。"""
        x, y = xy
        self._text(draw, (x, y), cn, size, color)
        return self._track(draw, int(x + self._w(cn, size) + 10), self._base(y, size), en, 13, color)

    def _title(self, draw, xy, cn, en, size=20):
        """面板标题：加粗中文 + 字距加宽的英文。"""
        x, y = xy
        self._text(draw, (x, y), cn, size, WHITE, weight="bold")
        return self._track(draw, int(x + self._w(cn, size, "bold") + 16),
                           self._base(y, size, "bold"), en, 13, GRAY)

    def _cut(self, s, size, weight, max_width):
        """截到连省略号一起都不超出像素宽度为止：二分找出放得下的最长前缀（量宽度不便宜，别逐字试探）。"""
        room = max_width - self._w("…", size, weight)
        lo, hi = 0, len(s)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._w(s[:mid], size, weight) <= room:
                lo = mid
            else:
                hi = mid - 1
        return s[:lo]

    def _clip(self, s, size, weight, max_width):
        """只保留第一行；超出像素宽度时截断并以省略号收尾，保证文字不出面板。"""
        s = s.split("\n", 1)[0]
        return s if self._w(s, size, weight) <= max_width else self._cut(s, size, weight, max_width) + "…"

    def _wrap(self, s, size, max_width, max_lines=1):
        """按像素宽度折成最多 max_lines 行；装不下的截断，最后一行以省略号收尾。"""
        toks = _tokens(s)
        lines = []
        while toks and len(lines) < max_lines:
            line = ""
            while toks and (not line or self._w(line + toks[0], size) <= max_width):
                line += toks.pop(0)
            lines.append(line.rstrip())
        if toks:   # 还有没装下的内容
            lines[-1] = self._cut(lines[-1], size, "regular", max_width) + "…"
        return [self._clip(line, size, "regular", max_width) for line in lines] or [""]

    # ---------------- 圆点 ----------------
    @staticmethod
    def _circle_mask(r, ring=0, s=8):
        """抗锯齿圆点 / 圆环的遮罩：8 倍超采样画圆后缩小。"""
        n = r * 2
        im = Image.new("L", (n * s, n * s), 0)
        ImageDraw.Draw(im).ellipse((0, 0, n * s - 1, n * s - 1), fill=255)
        if ring:
            inner = Image.new("L", (n * s, n * s), 0)
            ImageDraw.Draw(inner).ellipse(
                (ring * s, ring * s, (n - ring) * s - 1, (n - ring) * s - 1), fill=255)
            im = Image.fromarray(np.maximum(np.array(im, np.int16) - np.array(inner, np.int16),
                                            0).astype(np.uint8))
        return im.resize((n, n), Image.LANCZOS)

    def _put_dot(self, img, cx, cy, color, ring=False):
        """把圆点印到图层上（cx, cy 为圆心）。ring=True 画空心圆环。"""
        m = self._ring if ring else self._dot
        img.paste(color, (int(cx - m.size[0] / 2), int(cy - m.size[1] / 2)), m)

    # ---------------- 模板 ----------------
    @staticmethod
    def _grain(arr):
        """整幅画面叠一层很轻的颗粒，避免大面积纯色显得发闷。"""
        noise = np.random.RandomState(20261212).randint(
            -2, 3, size=(arr.shape[0], arr.shape[1], 1), dtype=np.int16)
        return np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def _build_template(self):
        s = 2
        layer = Image.new("RGB", (self.w * s, self.h * s), BG)
        self._draw_frames(_Pen(ImageDraw.Draw(layer), s))
        img = layer.resize((self.w, self.h), Image.LANCZOS)
        img = Image.fromarray(self._grain(np.array(img)))
        self._draw_static(ImageDraw.Draw(img))
        return img

    @staticmethod
    def _panel(p, box, chamfer=0):
        """面板：深色底 + 1px 边线 + 左上 / 右下的橙色角标；chamfer>0 时右上角切斜角。"""
        x1, y1, x2, y2 = box
        if chamfer:
            pts = [(x1 + 0.5, y1 + 0.5), (x2 - chamfer - 0.5, y1 + 0.5),
                   (x2 - 0.5, y1 + chamfer + 0.5), (x2 - 0.5, y2 - 0.5), (x1 + 0.5, y2 - 0.5)]
            p.poly(pts, fill=PANEL)
            p.polyline(pts + [pts[0]], fill=HAIR, width=1)
            p.line((x2 - chamfer, y1, x2, y1 + chamfer), fill=ORANGE, width=2)
        else:
            p.rect(box, fill=PANEL, outline=HAIR, width=1)
        p.line((x1, y1, x1 + 20, y1), fill=ORANGE, width=2)
        p.line((x1, y1, x1, y1 + 20), fill=ORANGE, width=2)
        p.line((x2 - 20, y2, x2, y2), fill=ORANGE, width=2)
        p.line((x2, y2 - 20, x2, y2), fill=ORANGE, width=2)

    def _draw_frames(self, p):
        # 外框 + 四角标记
        p.rect((20, 20, 1900, 1060), outline=FRAME, width=1)
        for x, y, dx, dy, col in ((20, 20, 1, 1, ORANGE), (1900, 20, -1, 1, FRAME),
                                  (20, 1060, 1, -1, FRAME), (1900, 1060, -1, -1, ORANGE)):
            p.line((x, y, x + dx * 16, y), fill=col, width=2)
            p.line((x, y, x, y + dy * 16), fill=col, width=2)

        # 页眉：橙色斜杠标 + 标题下方带折角的横线 + 右侧分隔线
        for i in range(3):
            x = 56 + i * 16
            p.poly([(x, 60), (x + 8, 48), (x + 15, 48), (x + 7, 60)], fill=ORANGE)
        p.line((56, RULE_Y, 232, RULE_Y), fill=ORANGE, width=2)
        p.line((232, RULE_Y, 244, RULE_Y + 6), fill=ORANGE, width=2)
        p.line((244, RULE_Y + 6, 1864, RULE_Y + 6), fill=HAIR, width=1)
        for x in (1500, 1740):   # 页眉右侧：视觉模式 | 帧率 (+ 网页端口) | 状态标牌
            p.line((x, 60, x, 124), fill=HAIR, width=1)

        # 三栏面板：中间的摄像头面板右上角切斜角
        self._panel(p, (LX, BODY_Y, LX + LW, BODY_B))
        self._panel(p, (MX, BODY_Y, MX + MW, BODY_B), chamfer=22)
        self._panel(p, (RX, VOICE_Y, RX + RW, VOICE_Y + VOICE_H))
        self._panel(p, (RX, COUNTS_Y, RX + RW, COUNTS_Y + COUNTS_H))
        self._panel(p, (RX, LOGS_Y, RX + RW, BODY_B))

        # 摄像头面板内部：标题条、画面占位、运行状态条的分隔线
        p.line((MX + 1, BODY_Y + CAP_H, MX + MW - 1, BODY_Y + CAP_H), fill=RULE, width=1)
        p.rect((VX, VY, VX + VW, VY + VH), fill=(17, 19, 24))
        p.line((MX + 1, STATUS_Y, MX + MW - 1, STATUS_Y), fill=RULE, width=1)

        # 仓储环境：温湿度块 + 列表分隔线 + 底部数据来源的分隔线
        p.rect((ENV_X1, 214, ENV_X2, 322), fill=PANEL_2)
        p.line((ENV_MID, 230, ENV_MID, 306), fill=RULE, width=1)
        for i in range(len(ENV_ROWS) - 1):
            y = ENV_ROW_Y + (i + 1) * ENV_ROW_H
            p.line((ENV_X1, y, ENV_X2, y), fill=RULE, width=1)
        p.line((ENV_X1, 952, ENV_X2, 952), fill=RULE, width=1)

        # 语音交互：行与行之间的细线（每行左侧的强调色竖条和文字一样高，随内容画在动态层）
        for _top, bottom in self._voice_rows()[:-1]:
            p.line((RX + 24, bottom, RX + RW - 24, bottom), fill=RULE, width=1)

    def _draw_static(self, d):
        # 页眉
        self._track(d, 124, 59, "SMART SORTING / WAREHOUSE LINE 01", 14, GRAY)
        self._text(d, (54, 66), "智能仓储物流分拣系统", 42, WHITE, weight="bold")
        self._label(d, (1256, 64), "视觉模式", "VISION")
        self._text(d, (1256, 86), VISION_LABEL.get(config.VISION_MODE, config.VISION_MODE.upper()),
                   22, WHITE, weight="bold")
        self._fps_end = self._label(d, (1528, 64), "帧率", "FPS")

        # 左栏：仓储环境
        self._title(d, (72, 172), "仓储环境", "ENVIRONMENT")
        self._label(d, (84, 230), "温度", "TEMP")
        self._label(d, (ENV_MID + 12, 230), "湿度", "HUMI")
        for i, (code, label, _key, _unit) in enumerate(ENV_ROWS):
            ry = ENV_ROW_Y + i * ENV_ROW_H          # 代号、标签、数值同在 ry + 54 这条基线上
            self._text(d, (72, ry + 38), code, 13, ORANGE_T)
            self._text(d, (116, ry + 32), label, 18, GRAY)

        # 中栏：摄像头画面 + 运行状态
        self._title(d, (MX + 24, 168), "摄像头画面", "CAMERA / LIVE")
        self._track_r(d, MX + MW - 44, 191, "DEEP CAM / 640×480")
        self._title(d, (MX + 24, STATUS_Y + 20), "运行状态", "STATUS")
        for i, label in enumerate(STATUS_LABELS):
            self._text(d, self._status_pos(i), label, 16, GRAY)
        self._text(d, (VX + 24, VY + VH - 52), "等待摄像头画面…", 20, GRAY)

        # 右栏：语音交互 / 分拣统计 / 事件日志
        self._title(d, (RX + 26, VOICE_Y + 14), "语音交互", "VOICE")
        for i, half in enumerate((3, 7, 5, 2)):      # 标题右侧的四根音量短线
            bx = RX + RW - 72 + i * 7
            d.rectangle((bx, VOICE_Y + 32 - half, bx + 2, VOICE_Y + 32 + half), fill=GRAY)
        for (cn, en, _lines, _color), (top, _bottom) in zip(VOICE_ROWS, self._voice_rows()):
            self._label(d, (RX + 36, top + 23), cn, en, size=15)   # 标签和内容的第一行同基线

        self._title(d, (RX + 26, COUNTS_Y + 14), "分拣统计", "COUNTS")
        self._track_r(d, RX + RW - 24, COUNTS_Y + 37, "SHARE OF TOTAL")
        for i, c in enumerate(("red", "yellow", "blue", "purple")):
            x = RX + 24 + i * COUNT_COL_W
            name = config.COLOR_NAMES_CN[c] + "色方块"
            self._text(d, (x, COUNTS_Y + 56), name, 18, WHITE)
            self._track(d, int(x + self._w(name, 18) + 14), COUNTS_Y + 77, "SITE " + "ABCD"[i])

        self._title(d, (RX + 26, LOGS_Y + 14), "事件日志", "EVENT LOG")
        self._track_r(d, RX + RW - 24, LOGS_Y + 37, "LATEST %d" % LOG_N)

        # 页脚快捷键：按键名 + 说明
        x = 56
        for key, label in (("SPACE", "说话"), ("S", "开始"), ("P", "暂停"), ("R", "继续"),
                           ("X", "停止"), ("1", "单次"), ("ESC", "退出")):
            k = "[" + key + "]"
            self._text(d, (x, 1034), k, 13, WHITE)
            lx = x + self._w(k, 13) + 9
            self._text(d, (int(lx), 1033), label, 14, GRAY)
            x = int(lx + self._w(label, 14) + 30)

    # ---------------- 动态层 ----------------
    def update_overlay(self, snap, extra=None):
        """按需刷新动态文字层（带脏检查，无变化直接跳过）。"""
        extra = extra or {}
        state = snap.get("state", "IDLE")
        state_cn = snap.get("state_cn", state)
        counts = snap.get("counts", {})
        c_tuple = tuple(int(counts.get(c, 0)) for c in ("red", "yellow", "blue", "purple"))
        fps_i = int(round(_num(extra.get("fps", 0))))
        web_port = extra.get("web_port", 0)
        # 提示要如实：没开网页控制台（app.py 不加 --web）就不提它，语音没起来就不让人按空格
        if extra.get("asr"):
            asr = extra["asr"]
        elif extra.get("voice", True):
            asr = "按住空格说话，或在网页控制台操作" if web_port else "按住空格说话"
        else:
            asr = "语音未启用，可在网页控制台操作" if web_port else "语音未启用"
        reply = extra.get("reply") or "待命中"
        logs = tuple(snap.get("logs", [])[-LOG_N:])
        intent = extra.get("intent")
        intent = tuple(intent)[:3] if isinstance(intent, (tuple, list)) and intent else None
        sensors = extra.get("sensors") or {}
        s_key = tuple(round(_num(sensors.get(k)), 1) for k in
                      ("rangeLaser", "temp", "humi", "illume", "adcMic", "co2", "tvoc", "rangeRadar"))
        gesture = extra.get("gesture") or "未触发"
        dry_run = bool(extra.get("dry_run"))

        key = (state, state_cn, c_tuple, bool(snap.get("arm_busy")),
               bool(snap.get("single_mode")), int(snap.get("total", 0)),
               fps_i, asr, reply, intent, logs, bool(sensors.get("connect")), s_key,
               gesture, dry_run, web_port)
        if key == self._last_key:
            return
        self._last_key = key

        img = self.template.copy()
        d = ImageDraw.Draw(img)

        self._draw_tag(img, d, state, state_cn)
        self._text(d, (1528, 79), "%d" % fps_i, 28, WHITE, weight="bold")
        if web_port:
            self._track(d, self._fps_end + 18, 80, "WEB :%d" % web_port, 13, ORANGE_T)

        self._draw_env(img, d, sensors, dry_run)
        self._draw_counts(d, c_tuple)
        self._draw_status(img, d, snap, state, gesture, dry_run, bool(sensors.get("connect")))
        self._draw_voice(d, asr, reply, intent, extra)
        self._draw_logs(d, logs)

        # 页脚右侧：机械臂状态
        busy = bool(snap.get("arm_busy"))
        arm = "执行中" if busy else "空闲"
        x = int(1864 - self._w(arm, 16, "bold"))
        self._text(d, (x, 1032), arm, 16, ORANGE if busy else GRAY, weight="bold")
        self._text(d, (x - 10 - self._w("机械臂", 14), 1033), "机械臂", 14, GRAY)

        self.canvas = np.array(img)[:, :, ::-1].copy()
        np.copyto(self._view, self.canvas)
        self._canvas_ts = time.time()

    def _draw_tag(self, img, d, state, state_cn):
        """页眉右侧的状态标牌：运行 = 橙色实底，暂停 = 橙色描边，异常 = 红橙色。"""
        st = STATE_META.get(state, STATE_META["IDLE"])
        x1, y1, x2, y2 = TAG
        d.rectangle((x1, y1, x2, y2), fill=st["fill"],
                    outline=st["ring"], width=2 if st["ring"] else 1)
        d.polygon([(x2 - 11, y2), (x2, y2 - 11), (x2, y2)], fill=BG)      # 右下角切角
        if st["ring"]:
            d.line((x2 - 11, y2, x2, y2 - 11), fill=st["ring"], width=1)
        self._put_dot(img, x1 + 23, y1 + 19, st["dot"])
        self._text(d, (x1 + 34, y1 + 12), st["en"], 13, st["text"], weight="bold")
        self._text(d, (x1 + 18, y1 + 32), state_cn, 22, st["text"], weight="bold")

    def _metric(self, d, x1, x2, value, unit, base=300):
        """大号数字 + 小单位；放不下时自动缩小字号。"""
        uw = self._w(unit, 14) + 4 if unit else 0
        for size in (44, 40, 36, 32, 28, 24):
            if self._w(value, size, "bold") + uw <= x2 - x1:
                break
        self._text(d, (x1, int(base - self._ascent(self._font(size, "bold")))), value, size,
                   WHITE, weight="bold")
        if unit:
            self._text(d, (int(x1 + self._w(value, size, "bold") + 4),
                           int(base - self._ascent(self._font(14)))), unit, 14, GRAY)

    def _draw_env(self, img, d, sensors, dry_run):
        """左栏“仓储环境”：下位机未连接或 dry-run 时没有真实读数，统一显示破折号。"""
        connect = bool(sensors.get("connect"))
        online = connect and not dry_run
        self._metric(d, 84, ENV_MID - 8, "%.1f" % _num(sensors.get("temp")) if online else "—", "°C")
        self._metric(d, ENV_MID + 12, ENV_X2 - 12, "%.0f" % _num(sensors.get("humi")) if online else "—", "%")
        for i, (_code, _label, k, unit) in enumerate(ENV_ROWS):
            ry = ENV_ROW_Y + i * ENV_ROW_H
            val = "%d" % int(round(_num(sensors.get(k)))) if online else "—"
            tx = LX + LW - 24
            if unit:
                self._text(d, (tx - int(self._w(unit, 14)), ry + 37), unit, 14, GRAY)
                tx -= int(self._w(unit, 14)) + 8
            self._text(d, (int(tx - self._w(val, 28, "bold")), ry + 20), val, 28, WHITE, weight="bold")

        # 数据来源：青色实心圆 = 在线，红橙色空心圆 = 未连接
        if dry_run:
            txt, col, dot = "模拟模式 / 无传感器读数", DIM, DIM
        elif connect:
            txt, col, dot = "传感器在线 / 下位机已连接", GRAY, TEAL
        else:
            txt, col, dot = "传感器离线 / 下位机未连接", FAULT, None
        self._put_dot(img, 78, 981, FAULT if dot is None else dot, ring=dot is None)
        self._text(d, (92, 968), txt, 15, col)

    def _draw_counts(self, d, c_tuple):
        """右栏“分拣统计”：四种颜色排成四列，分段条表示该颜色占累计分拣数的比例。"""
        total = sum(c_tuple)
        for i, num in enumerate(c_tuple):
            x = RX + 24 + i * COUNT_COL_W
            lit = min(SEG_N, max(1, int(round(SEG_N * num / float(total))))) if num else 0
            for j in range(SEG_N):
                sx = x + j * (SEG_W + SEG_GAP)
                d.rectangle((sx, COUNTS_Y + 136, sx + SEG_W - 1, COUNTS_Y + 143),
                            fill=ORANGE if j < lit else RULE)
            s = str(num)
            self._text(d, (x, COUNTS_Y + 84), s, 34, WHITE, weight="bold")
            self._text(d, (int(x + self._w(s, 34, "bold") + 8), COUNTS_Y + 108), "个", 13, GRAY)

    @staticmethod
    def _status_pos(i):
        """运行状态第 i 项的位置：三列两行，返回 (左端 x, 标签行框顶 y)。"""
        return MX + 24 + i % 3 * STATUS_COL_W, STATUS_ITEM_Y + i // 3 * STATUS_ROW_DY

    def _draw_status(self, img, d, snap, state, gesture, dry_run, connect):
        """摄像头面板底部的运行状态：橙 = 动作中，青 = 正常，灰 = 未激活。"""
        running = state == "RUNNING"
        busy = bool(snap.get("arm_busy"))
        single = bool(snap.get("single_mode"))
        if dry_run:
            link, link_col, dot = "模拟模式", DIM, DIM
        elif connect:
            link, link_col, dot = "已连接", TEAL, TEAL
        else:
            link, link_col, dot = "未连接", FAULT, None
        vals = [
            ("运行中" if running else "已停止", ORANGE if running else DIM),
            ("执行中" if busy else "空闲", ORANGE if busy else DIM),
            ("单次模式" if single else "连续模式", WHITE),
            ("%d 个" % int(snap.get("total", 0)), WHITE),
            (gesture, TEAL if gesture.startswith(("one", "ok")) else DIM),
            (link, link_col),
        ]
        for i, (v, col) in enumerate(vals):
            x, y = self._status_pos(i)
            self._text(d, (x + (18 if i == 5 else 0), y + 26), v, 32, col, weight="bold")
            if i == 5:   # 串口通信：值的左边有一枚状态点
                self._put_dot(img, x + 5, y + 50, FAULT if dot is None else dot, ring=dot is None)

    @staticmethod
    def _voice_rows():
        """语音交互卡片每一行的 (上边界, 下边界)：上下各留 12px，中间是内容。"""
        rows, y = [], VOICE_Y + 50
        for _cn, _en, lines, _color in VOICE_ROWS:
            rows.append((y, y + 24 + lines * VOICE_LH))
            y = rows[-1][1]
        return rows

    def _draw_voice(self, d, asr, reply, intent, extra):
        """右栏“语音交互”：识别 → 意图 → 回复；没有内容时显示灰色占位。"""
        width = RX + RW - 24 - VOICE_TX
        for i, ((_cn, _en, max_lines, color), (top, _bottom)) in enumerate(zip(VOICE_ROWS, self._voice_rows())):
            y = top + 12
            if i == 1:
                self._draw_intent(d, y, width, intent)
                n = 1
            else:
                text, has = (asr, extra.get("asr")) if i == 0 else (reply, extra.get("reply"))
                lines = self._wrap(text, 24, width, max_lines)
                for k, line in enumerate(lines):
                    self._text(d, (VOICE_TX, y + k * VOICE_LH), line, 24, WHITE if has else DIM)
                n = len(lines)
            # 左侧的强调色竖条（橙 = 识别，青 = 意图和回复），和文字一样高
            d.rectangle((RX + 24, y + 2, RX + 27, y + n * VOICE_LH - 8), fill=color)

    def _draw_intent(self, d, y, width, intent):
        """“意图”行：左边是大模型把这句话理解成的意图，右边是意图的来源。"""
        name, via, color = (tuple(intent) + ("", None))[:3] if intent else ("", "", None)
        text = INTENT_CN.get(name, name) or "—"
        if name == "pick" and color in config.COLOR_NAMES_CN:
            text = "抓取%s色方块" % config.COLOR_NAMES_CN[color]
        self._text(d, (VOICE_TX, y), self._clip(text, 24, "regular", width * 0.55), 24,
                   WHITE if name else DIM)
        if name:   # 意图的原始名称，如 START、QUERY
            self._track(d, int(VOICE_TX + self._w(text, 24) + 14), y + 29, name.upper(), 13, GRAY)
        src = INTENT_VIA.get(via, via) or "—"
        right = RX + RW - 24
        sx = int(right - self._w(src, 15, "bold"))
        self._text(d, (sx, y + 11), src, 15, TEAL if via == "llm" else GRAY, weight="bold")
        self._text(d, (sx - 10 - self._w("来源", 14), y + 12), "来源", 14, GRAY)

    def _draw_logs(self, d, logs):
        """右栏“事件日志”：时间和内容分两列，最后一条最亮并用橙色的方形节点。"""
        x_time, x_text = RX + 50, RX + 130
        y0 = LOGS_Y + 52
        if not logs:
            self._text(d, (x_time, y0), "暂无事件记录", 16, DIM)
            return
        n = len(logs)
        x_dot = RX + 34
        if n > 1:   # 竖线把各条日志的节点串起来
            d.line((x_dot, y0 + 10, x_dot, y0 + (n - 1) * LOG_PITCH + 10), fill=HAIR, width=1)
        for i, line in enumerate(logs):
            is_last = (i == n - 1)
            ly = y0 + i * LOG_PITCH
            col = WHITE if is_last else GRAY
            d.rectangle((x_dot - 3, ly + 7, x_dot + 3, ly + 13), fill=ORANGE if is_last else HAIR)
            head, _, tail = line.partition("  ")
            if len(head) == 8 and head[2] == ":" and tail:
                self._text(d, (x_time, ly + 2), head, 14, DIM)
                self._text(d, (x_text, ly), self._clip(tail, 16, "regular", RX + RW - 24 - x_text), 16, col)
            else:
                self._text(d, (x_time, ly), self._clip(line, 16, "regular", RX + RW - 24 - x_time), 16, col)

    # ---------------- 合成 ----------------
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
