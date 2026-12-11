# -*- coding: utf-8 -*-
"""线程安全事件总线：视觉 / 语音 / 手势 / UI 都往这里发事件，状态机统一消费。"""
import queue
import time


class EventBus:
    def __init__(self):
        self._q = queue.Queue()

    def put(self, type_, **payload):
        payload["type"] = type_
        payload.setdefault("ts", time.time())
        self._q.put(payload)

    def get(self, timeout=0.05):
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self, max_items=64):
        out = []
        while len(out) < max_items:
            try:
                out.append(self._q.get_nowait())
            except queue.Empty:
                break
        return out

    def qsize(self):
        return self._q.qsize()
