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
import json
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
        self._muted = False        # 暂停时静音（按 P 后不再说话）
        self._dropped = 0

    # ---------------- 生命周期 ----------------
    def run(self):
        try:
            legacy = _load_legacy()
            self.recorder = legacy.AudioRecorder(None)
            self._pick_mic()          # 优先阵列麦，避免选到摄像头自带麦
            self.asr = legacy.AsrOnline(None)
            self.tts = legacy.TtsOnline(None)
            self._apply_voice_profile()
            self._init_audio()
            self.available = True
            self.log("[Voice] 语音服务就绪（按住空格说话）")
            greet = self._voice_cfg().get("greeting") or _cfg("VOICE_GREETING", "")
            if greet:
                self.log("[Voice] 开机问候: %s" % greet)
                self.say(greet)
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
    def _pick_mic(self):
        """优先 ReSpeaker/阵列麦；避开摄像头麦和 HDMI/APE 虚拟设备。"""
        try:
            pa = self.recorder.audio
            best = None
            for i in range(pa.get_device_count()):
                d = pa.get_device_info_by_index(i)
                ch = int(d.get("maxInputChannels", 0) or 0)
                if ch <= 0:
                    continue
                name = str(d.get("name", "")).lower()
                score = min(ch, 4)
                if "respeaker" in name or "array" in name:
                    score += 100
                elif "usb" in name:
                    score += 30
                if "camera" in name:
                    score -= 60
                if "hdmi" in name or "ape" in name:
                    score -= 100
                if best is None or score > best[0]:
                    best = (score, i, ch, d.get("name"))
            if best:
                self.recorder.driveIndex = best[1]
                self.recorder.channels = 2 if best[2] >= 2 else 1
                self.log("[Voice] 麦克风: 设备%d %s" % (best[1], best[3]))
        except Exception as exc:
            self.log("[Voice] 麦克风选择失败，沿用 SDK 默认: %s" % exc)

    def _voice_cfg(self):
        """同目录 .voice_config.json 优先（不入 git，防止 config.py 被外部覆盖）。"""
        try:
            path = os.path.join(_cfg("BASE_DIR", "."), ".voice_config.json")
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _apply_voice_profile(self):
        try:
            ov = self._voice_cfg()
            self.tts.person = int(ov.get("person", _cfg("TTS_PERSON", 106)))
            self.tts.speed = int(ov.get("speed", _cfg("TTS_SPEED", 5)))
            self.tts.pitch = int(ov.get("pitch", _cfg("TTS_PITCH", 4)))
            self.tts.volume = int(ov.get("volume", _cfg("TTS_VOLUME", 5)))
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
    # ---------------- 静音控制 ----------------
    def mute(self):
        """立即停止当前播报并清空队列；静音期间不再说话。"""
        self._muted = True
        while True:
            try:
                self._say_q.get_nowait()
                self._dropped += 1
            except queue.Empty:
                break
        try:
            import pygame
            pygame.mixer.music.stop()
        except Exception:
            pass
        self.log("[Voice] 已静音（暂停分拣）")

    def unmute(self):
        if self._muted:
            self._muted = False
            self.log("[Voice] 恢复播报")

    def say(self, text):
        if not text:
            return
        if self._muted:
            self._dropped += 1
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
                ok = self._play(out)
                self.log("[Voice] 播报%s: %s" % ("" if ok else "(播放失败)", text))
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

    @staticmethod
    def _clean_reply(text):
        """去掉 markdown/表情，避免 TTS 念出奇怪符号。"""
        try:
            import re
            text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", str(text))
            text = text.replace("*", "").replace("#", "").replace("`", "").replace("_", " ")
            text = re.sub(r"\s+", " ", text).strip()
            return text[:140]
        except Exception:
            return str(text)[:140]

    # ---------------- 传感器问答 ----------------
    SENSOR_TEXT = {
        "temp": ("温度", "%.1f", "摄氏度"),
        "humi": ("湿度", "%.0f", "%"),
        "illume": ("光照", "%.0f", "勒克斯"),
        "co2": ("二氧化碳", "%.0f", "ppm"),
        "tvoc": ("TVOC", "%.1f", "毫克每立方米"),
        "adcMic": ("环境音量", "%.0f", ""),
        "rangeLaser": ("激光测距", "%.0f", "毫米"),
        "rangeRadar": ("毫米波测距", "%.0f", "厘米"),
        "transSpeed": ("传送带速度", "%.3f", "米每秒"),
    }

    def _sensor_reply(self, key, sensors):
        """把传感器数值拼成口语回复。key 可以是单个、逗号分隔或 all。"""
        sensors = sensors or {}
        if not sensors or not sensors.get("connect", True):
            return "传感器还没有连上，暂时读不到数据。"
        if key == "transSpeed":
            return ("传送带设定速度 %.3f 米每秒，下位机回读 %.3f 米每秒。"
                    % (float(sensors.get("transSpeedCmd", 0) or 0), float(sensors.get("transSpeed", 0) or 0)))
        keys = list(self.SENSOR_TEXT.keys()) if key == "all" else [k.strip() for k in str(key).split(",")]
        parts = []
        for k in keys:
            meta = self.SENSOR_TEXT.get(k)
            if not meta:
                continue
            name, fmt, unit = meta
            try:
                val = float(sensors.get(k, 0) or 0)
            except Exception:
                val = 0.0
            text = name + " " + (fmt % val)
            if unit:
                text += " " + unit
            parts.append(text)
        if not parts:
            return "没听清要问哪个传感器，可以说温度、湿度、光照、二氧化碳、TVOC、噪音或者测距。"
        return "，".join(parts) + "。"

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
        self.unmute()          # 再次说话即恢复播报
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
        try:
            ss = (snap or {}).get("sensors", {})
            if ss.get("connect", True):
                context += "，温度%.1f度 湿度%.0f%% 光照%.0f 二氧化碳%.0fppm TVOC%.1f 音量%.0f 激光%.0f毫米 毫米波%.0f厘米" % (
                    ss.get("temp", 0), ss.get("humi", 0), ss.get("illume", 0), ss.get("co2", 0),
                    ss.get("tvoc", 0), ss.get("adcMic", 0), ss.get("rangeLaser", 0), ss.get("rangeRadar", 0))
        except Exception:
            pass
        result = self.llm.parse_intent(text, context)
        intent, reply = result["intent"], result.get("reply", "")
        via = result.get("source", "?")       # llm = DeepSeek，local = 本地关键词
        self.log("[Voice] 意图=%s 来源=%s" % (intent, via))

        if intent == "chat":
            if not reply:
                reply = self.llm.chat(text, context)
            self.bus.put("chat", text=text, reply=reply, source="voice", via=via)
            if reply:
                self.say(self._clean_reply(reply))
        elif intent == "sensor":
            # 本地传感器问答：从快照取实时数值，直接播报
            reply = self._sensor_reply(result.get("sensor") or "all", (snap or {}).get("sensors", {}))
            self.bus.put("chat", text=text, reply=reply, source="voice", via=via)
            if reply:
                self.say(reply)
            return
        elif intent == "pick":
            color = result.get("color")
            if color:
                self.bus.put("cmd", name="pick", color=color, source="voice", via=via)
                reply = reply or ("好的，挑一个%s方块" % _cfg("COLOR_NAMES_CN", {}).get(color, color))
            else:
                reply = "没听出要挑哪种颜色"
            if reply:
                self.say(self._clean_reply(reply))
        else:
            # start/pause/resume/stop/query/single 等：状态机会生成自己的 say 动作并播报，
            # 这里不能再播一次（否则同一句话会说两遍）
            self.bus.put("cmd", name=intent, source="voice", via=via)
