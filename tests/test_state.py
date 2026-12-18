# -*- coding: utf-8 -*-
"""状态机单元测试（纯逻辑，不需要硬件/GPU）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from state import SortingMachine, State  # noqa: E402
import config  # noqa: E402


def run(events):
    m = SortingMachine()
    out = []
    for ev in events:
        out.extend(m.handle(ev))
    return m, out


def test_start_pause_resume():
    m, acts = run([{"type": "cmd", "name": "start", "source": "test"}])
    assert m.state == State.RUNNING, m.state
    assert any(a["kind"] == "conveyor" and a["on"] for a in acts)

    m, acts = run([{"type": "cmd", "name": "start", "source": "t"},
                   {"type": "cmd", "name": "pause", "source": "t"}])
    assert m.state == State.PAUSED
    assert any(a["kind"] == "conveyor" and not a["on"] for a in acts)

    m, _ = run([{"type": "cmd", "name": "start", "source": "t"},
                {"type": "cmd", "name": "pause", "source": "t"},
                {"type": "cmd", "name": "resume", "source": "t"}])
    assert m.state == State.RUNNING

    m, _ = run([{"type": "cmd", "name": "start", "source": "t"},
                {"type": "cmd", "name": "stop", "source": "t"}])
    assert m.state == State.IDLE


def test_pick_flow():
    m, acts = run([{"type": "cmd", "name": "start", "source": "t"},
                   {"type": "cube", "color": "red"}])
    assert any(a["kind"] == "pick" and a["color"] == "red" for a in acts)
    assert m.arm_busy and m.pending_color == "red"
    # 忙时不再接受新目标
    _, acts = run([{"type": "cmd", "name": "start", "source": "t"},
                   {"type": "cube", "color": "red"},
                   {"type": "cube", "color": "blue"}])
    assert m.pending_color == "red"
    assert m.counts["red"] == 0
    # 完成
    m, _ = run([{"type": "cmd", "name": "start", "source": "t"},
                {"type": "cube", "color": "red"},
                {"type": "pick_done", "color": "red", "ok": True}])
    assert m.counts["red"] == 1 and m.total == 1
    assert m.state == State.RUNNING


def test_pick_failure_enters_error():
    m, _ = run([{"type": "cmd", "name": "start", "source": "t"},
                {"type": "cube", "color": "blue"},
                {"type": "pick_done", "color": "blue", "ok": False}])
    assert m.state == State.ERROR
    assert "失败" in m.last_error


def test_single_mode_gesture():
    m, _ = run([{"type": "gesture", "name": "one", "conf": 0.9}])
    assert m.state == State.RUNNING and m.single_mode
    m, _ = run([{"type": "gesture", "name": "one", "conf": 0.9},
                {"type": "cube", "color": "yellow"},
                {"type": "pick_done", "color": "yellow", "ok": True}])
    assert m.state == State.PAUSED
    assert not m.single_mode
    assert m.counts["yellow"] == 1


def test_ok_gesture():
    m, _ = run([{"type": "gesture", "name": "ok", "conf": 0.9}])
    assert m.state == State.RUNNING
    m, _ = run([{"type": "gesture", "name": "ok", "conf": 0.9},
                {"type": "cmd", "name": "pause", "source": "t"},
                {"type": "gesture", "name": "ok", "conf": 0.9}])
    assert m.state == State.RUNNING


def test_ignored_when_idle():
    m, acts = run([{"type": "cube", "color": "red"}])
    assert acts == [] and m.state == State.IDLE


def test_belt_waits_for_arm():
    pick = {"type": "cmd", "name": "pick", "color": "red", "source": "t"}
    # 空闲时手动抓取，然后说"开始"：抓完之前不能开带，否则方块会从夹爪底下穿过去
    m, acts = run([pick, {"type": "cmd", "name": "start", "source": "t"}])
    assert m.state == State.RUNNING and m.arm_busy
    assert not any(a["kind"] == "conveyor" for a in acts)
    # 抓完才开带
    m, acts = run([pick, {"type": "cmd", "name": "start", "source": "t"},
                   {"type": "pick_done", "color": "red", "ok": True}])
    assert [a for a in acts if a["kind"] == "conveyor"] == [{"kind": "conveyor", "on": True}]
    assert m.counts["red"] == 1
    # 自动抓取途中暂停再继续：同样等抓完（开带、发现方块停带、暂停再停一次，"继续"没有开带）
    m, acts = run([{"type": "cmd", "name": "start", "source": "t"},
                   {"type": "cube", "color": "blue"},
                   {"type": "cmd", "name": "pause", "source": "t"},
                   {"type": "cmd", "name": "resume", "source": "t"}])
    assert m.state == State.RUNNING and m.arm_busy
    assert [a["on"] for a in acts if a["kind"] == "conveyor"] == [True, False, False]
    # 手动抓取途中切到单次模式：全程不开带
    m, acts = run([pick, {"type": "gesture", "name": "one", "conf": 0.9},
                   {"type": "pick_done", "color": "red", "ok": True}])
    assert m.state == State.PAUSED
    assert [a["on"] for a in acts if a["kind"] == "conveyor"] == [False]


def test_failure_auto_resume_only_mid_run():
    start = {"type": "cmd", "name": "start", "source": "t"}
    pick = {"type": "cmd", "name": "pick", "color": "red", "source": "t"}
    fail = {"type": "pick_done", "color": "red", "ok": False}
    # 空闲时的手动抓取失败：停在异常，不能自己把传送带开起来
    m, acts = run([pick, fail])
    assert m.state == State.ERROR and not m.auto_resume
    assert not any(a["kind"] == "conveyor" and a["on"] for a in acts)
    # 分拣途中失败：允许自动恢复，恢复后还是连续分拣
    m, _ = run([start, pick, fail])
    assert m.state == State.ERROR and m.auto_resume
    m.handle({"type": "cmd", "name": "start", "source": "auto"})
    assert m.state == State.RUNNING and not m.single_mode
    # 抓取期间用户已经暂停 / 停止：不自动恢复
    m, _ = run([start, pick, {"type": "cmd", "name": "pause", "source": "t"}, fail])
    assert m.state == State.ERROR and not m.auto_resume
    m, _ = run([start, pick, {"type": "cmd", "name": "stop", "source": "t"}, fail])
    assert m.state == State.ERROR and not m.auto_resume
    # 单次模式的失败：single_mode 保留，恢复时回到单次，不会变成连续分拣
    m, _ = run([{"type": "gesture", "name": "one", "conf": 0.9},
                {"type": "cube", "color": "yellow"},
                {"type": "pick_done", "color": "yellow", "ok": False}])
    assert m.state == State.ERROR and m.auto_resume and m.single_mode
    m.handle({"type": "cmd", "name": "single", "source": "auto"})
    assert m.state == State.RUNNING and m.single_mode


def test_stuck_pick_watchdog():
    # 抓取一直不回 pick_done（线程挂住）：tick 超时后按失败处理，别一直占着机械臂
    m = SortingMachine(arm_stuck=-1.0)
    m.handle({"type": "cmd", "name": "pick", "color": "red", "source": "t"})
    assert m.arm_busy
    acts = m.handle({"type": "tick"})
    assert m.state == State.ERROR and not m.arm_busy and "超时" in m.last_error
    assert any(a["kind"] == "conveyor" and not a["on"] for a in acts)
    # 机械臂空闲、或者还没到时限：tick 什么都不做
    m = SortingMachine(arm_stuck=-1.0)
    assert m.handle({"type": "tick"}) == [] and m.state == State.IDLE
    m = SortingMachine(arm_stuck=60.0)
    m.handle({"type": "cmd", "name": "pick", "color": "red", "source": "t"})
    assert m.handle({"type": "tick"}) == [] and m.arm_busy
    # 默认时限比一轮抓取（停稳 + 抓 + 放 + 回位）的全部超时加起来还长，正常抓取不会误触发
    assert SortingMachine().arm_stuck >= 4 * config.ARM_TIMEOUT


def test_stop_during_pick():
    # 抓取途中按停止：状态回到空闲并记一条提示；机械臂这一轮做完后照常计数，但不再开带
    m, acts = run([{"type": "cmd", "name": "start", "source": "t"},
                   {"type": "cube", "color": "blue"},
                   {"type": "cmd", "name": "stop", "source": "t"}])
    assert m.state == State.IDLE and m.arm_busy
    assert any("先做完" in line for line in m.logs)
    assert [a["on"] for a in acts if a["kind"] == "conveyor"] == [True, False, False]
    acts = m.handle({"type": "pick_done", "color": "blue", "ok": True})
    assert not m.arm_busy and m.counts["blue"] == 1 and m.state == State.IDLE
    assert not any(a["kind"] == "conveyor" and a["on"] for a in acts)
    # 停止后运行时长清零
    assert m.snapshot()["elapsed"] == 0.0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("全部 %d 个状态机测试通过" % len(tests))
