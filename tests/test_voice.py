# -*- coding: utf-8 -*-
"""语音模块单元测试：意图解析 + 播报去重（纯逻辑，不需要硬件/网络）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bus import EventBus  # noqa: E402
from state import SortingMachine  # noqa: E402
from voice.llm import LLMClient  # noqa: E402
from voice.asr_tts import VoiceService  # noqa: E402


def _local_llm():
    c = LLMClient(logger=lambda s: None)
    c.enabled = False          # 强制走本地关键词，测试不依赖网络/Key
    return c


def test_local_intent():
    c = _local_llm()
    cases = [
        ("开始分解", "start"), ("暂停一下", "pause"), ("继续", "resume"),
        ("停止分拣", "stop"), ("分拣了多少个", "query"),
        ("只分一个", "single"), ("你好", "chat"),
    ]
    for text, want in cases:
        r = c.parse_intent(text)
        assert r["intent"] == want, (text, r)
    r = c.parse_intent("把红色的挑出来")
    assert r["intent"] == "pick" and r["color"] == "red", r
    # 否定表达不应触发动作
    assert c.parse_intent("不要开始")["intent"] == "chat"
    assert c.parse_intent("别暂停")["intent"] == "chat"


def test_no_duplicate_say():
    """命令类意图由状态机播报，语音层不应再播一遍。"""
    class DummyASR:
        def speechRecognition(self):
            return "开始分拣"

    v = VoiceService(EventBus(), lambda: {"state_cn": "空闲",
                                          "counts": {"red": 0, "yellow": 0, "blue": 0, "purple": 0},
                                          "total": 0},
                     logger=lambda s: None)
    v.available = True
    v._audio_ok = False
    v.asr = DummyASR()
    v._handle_utterance()
    assert v._say_q.qsize() == 0, list(v._say_q.queue)
    m = SortingMachine()
    acts = []
    for ev in v.bus.drain():
        acts.extend(m.handle(ev))
    assert any(a.get("kind") == "say" for a in acts), acts


def test_pick_and_chat_are_spoken():
    class DummyASR:
        def __init__(self, text):
            self.text = text

        def speechRecognition(self):
            return self.text

    for text in ("挑一个红色的", "你好"):
        v = VoiceService(EventBus(), lambda: {"state_cn": "空闲", "counts": {}, "total": 0},
                         logger=lambda s: None)
        v.available = True
        v._audio_ok = False
        v.asr = DummyASR(text)
        v._handle_utterance()
        assert v._say_q.qsize() >= 1, text


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("全部 %d 个语音测试通过" % len(tests))
