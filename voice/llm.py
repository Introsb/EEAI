# -*- coding: utf-8 -*-
"""
DeepSeek 语音指令理解

两种模式：
1. 有可用 API Key：把 ASR 文本 + 当前系统状态发给 DeepSeek，返回结构化意图 JSON
2. Key 不可用/网络异常：退回本地关键词匹配，保证语音控制仍然可用

意图白名单：start / pause / resume / stop / query / single / pick / chat
"""
import json
import re
from urllib.request import Request, urlopen

import config

INTENTS = {"start", "pause", "resume", "stop", "query", "single", "pick", "chat"}

# 百度 ASR 的同音误识别 -> 标准说法（"分拣"经常被识别成"分解"）
HOMOPHONES = [
    ("分解", "分拣"), ("分检", "分拣"), ("分减", "分拣"),
    ("机戒", "机械"), ("机谢", "机械"),
    ("接续", "继续"), ("继需", "继续"),
    ("停纸", "停止"), ("停至", "停止"),
    ("树量", "数量"), ("数亮", "数量"),
]

COLOR_WORDS = {
    "红": "red", "橙": "red", "yellow": "yellow", "黄": "yellow",
    "蓝": "blue", "紫": "purple", "绿": "green",
}
COLOR_CN = {"red": "红", "yellow": "黄", "blue": "蓝", "purple": "紫", "green": "绿"}

PICK_WORDS = ["挑", "拿", "抓", "取", "拣出", "选"]

SYSTEM_PROMPT = (
    "你是智能分拣系统的语音指令解析器。用户说一句话，你要判断意图。"
    "只输出一个 JSON，不要输出其它内容，格式："
    '{"intent":"start|pause|resume|stop|query|single|pick|chat",'
    '"color":"red|yellow|blue|purple|green|none","reply":"给用户的中文口语回复"}'
    "。规则：开始/启动/开工 -> start；暂停/停一下 -> pause；继续 -> resume；"
    "停止/结束 -> stop；查询数量/分拣了多少/统计 -> query；单次/只分一个 -> single；"
    "挑/抓/拿某个颜色的方块 -> pick，并在 color 里填颜色；其它闲聊 -> chat。"
    "reply 要简短口语化，不超过 40 字，不要用列表或表情。"
)

# 本地关键词兜底（顺序即优先级）
KEYWORDS = [
    ("single", ["单次", "只分一个", "分一个", "一个就够"]),
    ("pause", ["暂停", "停一下", "等一下", "先停"]),
    ("resume", ["继续", "接着", "恢复"]),
    ("stop", ["停止", "结束", "收工", "关闭分拣"]),
    ("query", ["多少", "几个", "数量", "统计", "分拣了"]),
    ("start", ["开始", "启动", "开工", "分拣吧"]),
]


def _normalize(text):
    """同音纠错 + 去空白。"""
    text = (text or "").strip()
    for wrong, right in HOMOPHONES:
        text = text.replace(wrong, right)
    return text


def _extract_color(text):
    for word, color in COLOR_WORDS.items():
        if word in text:
            return color
    return None


class LLMClient:
    def __init__(self, key=None, timeout=12, logger=print):
        self.key = key or config.DEEPSEEK_KEY
        self.timeout = timeout
        self.log = logger
        self.enabled = bool(self.key) and "替换" not in self.key
        self.last_error = ""
        if not self.enabled:
            self.log("[LLM] 未配置有效 DeepSeek Key，使用本地关键词解析")

    # ---------------- 对外 ----------------
    def parse_intent(self, text, context=""):
        """返回 {'intent','reply','color','source'}，source = llm / local"""
        text = _normalize(text)
        if not text:
            return {"intent": "chat", "reply": "", "color": None, "source": "local"}

        if self.enabled:
            try:
                content = self._chat(SYSTEM_PROMPT, "系统状态：%s\n用户说：%s" % (context, text))
                data = self._extract_json(content)
                intent = data.get("intent", "chat")
                if intent not in INTENTS:
                    intent = "chat"
                color = data.get("color", "none")
                color = None if color in (None, "", "none") else color
                if intent == "pick" and color is None:
                    color = _extract_color(text)
                reply = str(data.get("reply", "")).strip()[:120]
                return {"intent": intent,
                        "reply": reply or self._local_reply(intent, context, color),
                        "color": color, "source": "llm"}
            except Exception as exc:
                self.last_error = str(exc)
                self.log("[LLM] 调用失败，回退本地关键词: %s" % exc)

        intent, color = self._local_intent(text)
        return {"intent": intent, "color": color,
                "reply": self._local_reply(intent, context, color), "source": "local"}

    def chat(self, text, context=""):
        if not self.enabled:
            return "现在连不上大模型，但本地控制还是可以用的。"
        try:
            return self._chat(
                "你是智能分拣机器人的语音助手，用中文口语回答，80 字以内，不要用列表或表情。",
                "系统状态：%s\n用户说：%s" % (context, text))
        except Exception as exc:
            self.last_error = str(exc)
            return "网络不太稳定，我暂时答不上来。"

    # ---------------- 内部 ----------------
    def _chat(self, system, user):
        body = json.dumps({
            "model": config.DEEPSEEK_MODEL,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.2,
            "max_tokens": 200,
        }).encode("utf-8")
        req = Request(config.DEEPSEEK_URL, body, {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + self.key,
        })
        with urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()

    @staticmethod
    def _extract_json(text):
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError("模型未返回 JSON: %s" % text[:80])
        return json.loads(match.group(0))

    @staticmethod
    def _local_intent(text):
        # 先看是不是"挑某个颜色"
        color = _extract_color(text)
        if color and any(w in text for w in PICK_WORDS):
            return "pick", color
        for intent, words in KEYWORDS:
            if any(w in text for w in words):
                return intent, None
        return "chat", None

    @staticmethod
    def _local_reply(intent, context, color=None):
        if intent == "pick":
            return "好的，挑一个%s方块" % COLOR_CN.get(color, "")
        return {
            "start": "开始分拣",
            "pause": "已暂停",
            "resume": "继续分拣",
            "stop": "已停止",
            "query": "当前统计：" + (context or "暂无数据"),
            "single": "单次分拣模式",
            "chat": "我在，你可以说开始、暂停、继续、停止、挑红色，或者查询数量。",
        }[intent]
