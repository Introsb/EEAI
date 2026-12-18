# -*- coding: utf-8 -*-
"""
统一任务状态机

唯一有权决定"传送带转不转、机械臂动不动"的地方。
其它模块（视觉/语音/手势/Panel）只发事件，不直接碰硬件。
"""
import time
from collections import deque
from enum import Enum

from config import ARM_TIMEOUT, COLOR_NAMES_CN


class State(str, Enum):
    IDLE = "IDLE"          # 空闲
    RUNNING = "RUNNING"    # 分拣中
    PAUSED = "PAUSED"      # 暂停
    ERROR = "ERROR"        # 异常（等待人工/语音复位）


CN_STATE = {
    State.IDLE: "空闲",
    State.RUNNING: "分拣中",
    State.PAUSED: "已暂停",
    State.ERROR: "异常",
}


class SortingMachine:
    def __init__(self, max_logs=200, arm_stuck=None):
        self.state = State.IDLE
        self.counts = {"red": 0, "yellow": 0, "blue": 0, "purple": 0, "green": 0}
        self.total = 0
        self.single_mode = False       # 数字 1 手势：只分拣一个
        self.arm_busy = False
        self.busy_since = 0.0          # 本轮抓取开始的时间，给卡死看门狗用
        # 一轮抓取 = 停稳 + 抓 + 放 + 回观察位，每个动作各自有 ARM_TIMEOUT 超时；超过这个总时长还没回 pick_done 就当卡死
        self.arm_stuck = 4 * ARM_TIMEOUT if arm_stuck is None else arm_stuck
        self.auto_resume = False       # 抓取失败后能否自动恢复分拣（见 _on_pick_done）
        self.pending_color = None
        self.last_error = ""
        self.error_at = 0.0
        self.started_at = None
        self.logs = deque(maxlen=max_logs)
        self._last_say = (0.0, "")

    # ---------------- 查询 ----------------
    def snapshot(self):
        return {
            "state": self.state.value,
            "state_cn": CN_STATE[self.state],
            "counts": dict(self.counts),
            "total": self.total,
            "single_mode": self.single_mode,
            "arm_busy": self.arm_busy,
            "pending_color": self.pending_color,
            "last_error": self.last_error,
            "logs": list(self.logs)[-8:],
            "elapsed": (time.time() - self.started_at) if self.started_at else 0.0,
        }

    def log(self, text):
        line = "%s  %s" % (time.strftime("%H:%M:%S"), text)
        self.logs.append(line)
        if getattr(self, "log_fn", None):
            self.log_fn(text)

    def counts_text(self):
        parts = ["%s%d" % (COLOR_NAMES_CN[c], self.counts[c]) for c in self.counts]
        return "、".join(parts) + "，共 %d 个" % self.total

    # ---------------- 事件入口 ----------------
    def handle(self, ev):
        """返回需要执行的动作列表，由 app 层执行。"""
        t = ev.get("type")
        if t == "cmd":
            return self._on_cmd(ev.get("name", ""), ev.get("source", "?"), ev.get("color"))
        if t == "gesture":
            return self._on_gesture(ev.get("name", ""), ev.get("conf", 0.0))
        if t == "cube":
            return self._on_cube(ev.get("color", "unknown"))
        if t == "pick_done":
            return self._on_pick_done(ev.get("color"), ev.get("ok", False))
        if t == "error":
            return self._on_error(ev.get("msg", "未知错误"))
        if t == "tick":
            return self._on_tick()
        return []

    # ---------------- 指令 ----------------
    def _on_cmd(self, name, source, color=None):
        self.log("指令[%s]: %s" % (source, name))
        if name == "start":
            if self.state == State.RUNNING:
                return [self._say("已经在分拣中")]
            self.state = State.RUNNING
            self.started_at = self.started_at or time.time()
            self.single_mode = False
            self.last_error = ""
            self.error_at = 0.0
            self.log("开始分拣")
            return self._feed() + [self._say("开始分拣")]

        if name == "pause":
            if self.state != State.RUNNING:
                return [self._say("当前没有在分拣")]
            self.state = State.PAUSED
            self.log("暂停分拣")
            if self.arm_busy:
                self.log("机械臂正在抓取，这一轮会先做完")
            return [self._conveyor(False), self._say("已暂停")]

        if name == "resume":
            if self.state != State.PAUSED:
                return [self._say("当前不是暂停状态")]
            self.state = State.RUNNING
            self.log("继续分拣")
            return self._feed() + [self._say("继续分拣")]

        if name == "stop":
            self.state = State.IDLE
            self.single_mode = False
            self.pending_color = None
            self.started_at = None
            self.log("停止分拣")
            if self.arm_busy:
                self.log("机械臂正在抓取，这一轮会先做完")
            return [self._conveyor(False), self._say("已停止")]

        if name == "query":
            return [self._say(self.counts_text())]

        if name == "single":
            return self._start_single()

        if name == "pick":
            if color not in self.counts:
                return [self._say("未知颜色")]
            if self.arm_busy:
                return [self._say("机械臂正忙")]
            self.arm_busy = True
            self.busy_since = time.time()
            self.pending_color = color
            self.log("手动抓取%s方块" % COLOR_NAMES_CN[color])
            return [{"kind": "pick", "color": color}]

        return []

    def _start_single(self):
        self.state = State.RUNNING
        self.started_at = self.started_at or time.time()
        self.single_mode = True
        self.log("单次分拣模式")
        return self._feed() + [self._say("单次分拣模式，放一个方块")]

    # ---------------- 手势 ----------------
    def _on_gesture(self, name, conf):
        if name == "one":
            self.log("手势: 1（单次模式, %.2f）" % conf)
            if self.state == State.RUNNING and self.single_mode:
                return [self._say("已经是单次模式")]
            return self._start_single()
        if name == "ok":
            self.log("手势: OK（确认）")
            if self.state == State.IDLE:
                return self._on_cmd("start", "手势OK")
            if self.state == State.PAUSED:
                return self._on_cmd("resume", "手势OK")
            return [self._say("已确认")]
        return []

    # ---------------- 视觉 ----------------
    def _on_cube(self, color):
        if self.state != State.RUNNING:
            return []
        if color not in self.counts:
            return []
        if self.arm_busy or self.pending_color:
            return []
        self.arm_busy = True
        self.busy_since = time.time()
        self.pending_color = color
        self.log("发现%s方块，停带抓取" % COLOR_NAMES_CN[color])
        # 先语音播报 + 停传送带，再执行抓取
        return [self._say("发现%s色方块，开始抓取" % COLOR_NAMES_CN[color]),
                self._conveyor(False), {"kind": "pick", "color": color}]

    def _on_pick_done(self, color, ok):
        self.arm_busy = False
        self.pending_color = None
        if not ok:
            # 分拣途中失败才自动恢复；空闲时的手动抓取失败、或者期间用户已经暂停/停止，就停在异常等人工处理
            resume = self.state == State.RUNNING
            actions = self._on_error("抓取%s方块失败" % COLOR_NAMES_CN.get(color, "?"))
            self.auto_resume = resume
            return actions
        if color in self.counts:
            self.counts[color] += 1
            self.total += 1
        self.log("%s方块分拣完成，累计 %d" % (COLOR_NAMES_CN.get(color, "?"), self.total))
        actions = [self._say("%s色方块分拣完成，累计%d个" % (
            COLOR_NAMES_CN.get(color, "?"), self.total))]
        if self.single_mode:
            self.single_mode = False
            self.state = State.PAUSED
            actions.append(self._conveyor(False))
            actions.append(self._say("单次分拣完成，" + self.counts_text()))
        elif self.state == State.RUNNING:
            actions.append(self._conveyor(True))   # 抓完继续送料
        return actions

    def _on_error(self, msg):
        self.error_at = time.time()
        self.state = State.ERROR
        self.arm_busy = False
        self.auto_resume = False
        self.pending_color = None
        self.last_error = msg
        self.log("异常: " + msg)
        return [self._conveyor(False), self._say("出错了，" + msg)]

    def _on_tick(self):
        """主循环每秒来一次。抓取线程挂住（下位机不回数据等）时不会再有 pick_done，这里兜底。"""
        if self.arm_busy and time.time() - self.busy_since > self.arm_stuck:
            return self._on_error("机械臂动作超时")
        return []

    # ---------------- 动作构造 ----------------
    @staticmethod
    def _conveyor(on):
        return {"kind": "conveyor", "on": bool(on)}

    def _feed(self):
        """开带送料。机械臂还在抓的时候不能开（方块会从夹爪底下穿过去），抓完由 _on_pick_done 开。"""
        return [] if self.arm_busy else [self._conveyor(True)]

    def _say(self, text, min_interval=1.5):
        """避免同一句话刷屏播报。"""
        now = time.time()
        last_ts, last_text = self._last_say
        if text == last_text and now - last_ts < min_interval:
            return {"kind": "noop"}
        self._last_say = (now, text)
        return {"kind": "say", "text": text}
