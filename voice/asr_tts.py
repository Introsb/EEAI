# -*- coding: utf-8 -*-
"""
语音交互服务（复用实验16的百度 ASR/TTS + DeepSeek 指令理解）

- 默认按住空格说话，松开自动识别；识别文本 -> 意图 -> 事件总线
- 状态机/大模型的回复 -> TTS 播报

针对"重启后就不灵"做过加固：
1. 所有 config 项都用 getattr 兜底，config.py 被覆盖也不会 AttributeError
2. 音频输出显式 pygame.mixer.init，失败自动换驱动重试；播报失败只降级不崩溃
3. 每条播报用独立临时文件（SDK 原来固定写 temp.mp3，连续播报会互相覆盖）
4. 播报串行化 + 队列限长，多余消息丢弃，避免积压后"排队重播"
5. 主循环 sleep，避免空转占满一个核
"""
import importlib.util
import os
import queue
import threading
import time

import config
from voice.llm import LLMClient


def _cfg(name, default):
    return getattr(config, name, default)


def _load_legacy():
    spec = importlib.util.spec_from_file_location("legacy_speech", config.LEGACY_SPEECH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VoiceService(threading.Thread):
    MAX_QUEUE = 3           # 播报队列上限，超过就丢最旧的

    def __init__(self, bus, snapshot_fn, logger=print):
        super().__init__(daemon=True)
        self.bus = bus
        self.snapshot_fn = snapshot_fn
        self.log = logger
        self.running = False
        self.available = False
        self._say_q = queue.Queue()
        self.llm = LLMClient()
        self.recorder = None
        self.player = None
        self.asr = None
        self.tts = None
        self._audio_ok = False
        self._tts_seq = 0
        self._play_lock = threading.Lock()
        self._playing = False
        self._dropped = 0

    # ---------------- 生命周期 ----------------
    def run(self):
        try:
            legacy = _load_legacy()
            self.recorder = legacy.AudioRecorder(None)
            self.asr = legacy.AsrOnline(None)
            self.tts = legacy.TtsOnline(None)
            self._apply_voice_profile()
            self._init_audio()
            self.available = True
            self.log("[Voice] 语音服务就绪（按住空格说话）")
        except Exception as exc:
            self.log("[Voice] 语音初始化失败，语音功能关闭: %s" % exc)
            return

        self.running = True
        while self.running:
            try:
                self._flush_say()
                if self.recorder.finish:
                    self.recorder.finish = False
                    if not self._playing:      # 播报时不录音，避免自己听自己
                        self._handle_utterance()
            except Exception as exc:
                self.log("[Voice] 循环异常: %s" % exc)
                time.sleep(0.5)
            time.sleep(0.02)                   # 让出 GIL

    def stop(self):
        self.running = False

    # ---------------- 音色 / 音频输出 ----------------
    def _apply_voice_profile(self):
        try:
            self.tts.person = _cfg("TTS_PERSON", 106)
            self.tts.speed = _cfg("TTS_SPEED", 5)
            self.tts.pitch = _cfg("TTS_PITCH", 4)
            self.tts.volume = _cfg("TTS_VOLUME", 5)
            self.log("[Voice] TTS 音色 per=%d spd=%d pit=%d vol=%d" % (
                self.tts.person, self.tts.speed, self.tts.pitch, self.tts.volume))
        except Exception as exc:
            self.log("[Voice] 音色设置失败，用 SDK 默认: %s" % exc)

    def _init_audio(self):
        """显式初始化 pygame.mixer；SDK 的 AudioPlayer 只 pygame.init()，mixer 常起不来。"""
        try:
            import pygame
        except Exception as exc:
            self.log("[Voice] pygame 不可用: %s" % exc)
            return
        for driver in (None, "alsa", "pulse"):
            try:
                if driver:
                    os.environ["SDL_AUDIODRIVER"] = driver
                pygame.mixer.quit()
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=1024)
                self._audio_ok = True
                self.log("[Voice] 音频输出就绪 driver=%s %s" % (
                    driver or "default", pygame.mixer.get_init()))
                return
            except Exception as exc:
                self.log("[Voice] 音频输出初始化失败 driver=%s: %s" % (driver or "default", exc))
        self._audio_ok = False
        self.log("[Voice] 无可用音频输出：只识别、不播报")

    def _play(self, path):
        if not self._audio_ok:
            return False
        import pygame
        with self._play_lock:
            self._playing = True
            try:
                pygame.mixer.music.load(path)
                pygame.mixer.music.play()
                t0 = time.time()
                while pygame.mixer.music.get_busy() and time.time() - t0 < 30:
                    pygame.time.wait(40)
                pygame.mixer.music.stop()
                return True
            except Exception as exc:
                self.log("[Voice] 播放失败: %s" % exc)
                return False
            finally:
                self._playing = False

    # ---------------- 说话/播报 ----------------
    def say(self, text):
        if not text:
            return
        if self._say_q.qsize() > self.MAX_QUEUE:
            try:
                self._say_q.get_nowait()
                self._dropped += 1
            except queue.Empty:
                pass
        self._say_q.put(text)

    def _flush_say(self):
        try:
            text = self._say_q.get_nowait()
        except queue.Empty:
            return
        if not self.available:
            self.log("[Voice] 播报: %s" % text)
            return
        if not self._audio_ok:
            self.log("[Voice] 播报(静音): %s" % text)
            return
        self._tts_seq += 1
        path = os.path.join("/tmp", "tts_%06d.mp3" % (self._tts_seq % 1000000))
        try:
            self.tts.audioPath = path          # 每条独立文件，避免互相覆盖
            out = self.tts.speechTransfer(text)
            if out and os.path.exists(out):
                self._play(out)
            else:
                self.log("[Voice] TTS 合成失败: %s" % text)
        except Exception as exc:
            self.log("[Voice] 播报异常: %s" % exc)
        finally:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass

    # ---------------- 识别 ----------------
    def _handle_utterance(self):
        try:
            text = self.asr.speechRecognition()
        except Exception as exc:
            self.log("[Voice] 识别异常: %s" % exc)
            return
        if not text:
            self.log("[Voice] 未识别到内容")
            return
        self.log("[Voice] 识别: %s" % text)
        self.bus.put("asr", text=text)

        snap = self.snapshot_fn() if self.snapshot_fn else {}
        context = "状态=%s，红%d 黄%d 蓝%d 紫%d，共%d" % (
            snap.get("state_cn", "?"),
            snap.get("counts", {}).get("red", 0),
            snap.get("counts", {}).get("yellow", 0),
            snap.get("counts", {}).get("blue", 0),
            snap.get("counts", {}).get("purple", 0),
            snap.get("total", 0),
        )
        result = self.llm.parse_intent(text, context)
        intent, reply = result["intent"], result.get("reply", "")
        via = result.get("source", "?")       # llm = DeepSeek，local = 本地关键词
        self.log("[Voice] 意图=%s 来源=%s" % (intent, via))

        if intent == "chat":
            if not reply:
                reply = self.llm.chat(text, context)
            self.bus.put("chat", text=text, reply=reply, source="voice", via=via)
        elif intent == "pick":
            color = result.get("color")
            if color:
                self.bus.put("cmd", name="pick", color=color, source="voice", via=via)
                reply = reply or ("好的，挑一个%s方块" % _cfg("COLOR_NAMES_CN", {}).get(color, color))
            else:
                reply = "没听出要挑哪种颜色"
        else:
            self.bus.put("cmd", name=intent, source="voice", via=via)
        if reply:
            self.say(reply)
