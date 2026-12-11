# -*- coding: utf-8 -*-
"""状态机单元测试（纯逻辑，不需要硬件/GPU）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from state import SortingMachine, State  # noqa: E402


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


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("全部 %d 个状态机测试通过" % len(tests))
