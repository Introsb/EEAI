# -*- coding: utf-8 -*-
"""第二个摄像头（/dev/deepCamera，固定朝向桌面/操作区）读手势。

用 MediaPipe Gesture Recognizer（8 类手势，模型在 /root/~/aibox_project/models/gesture_recognizer.task）。
识别结果经过多帧投票 + 冷却后，写入 /tmp/sorting_cmd 作为指令（start/pause/resume/stop/single/pick <color>）。

启动（用带 mediapipe 的 venv39）:
    /root/venv39/bin/python gesture_worker.py
"""
import json
import os
import sys
import time
from collections import deque, Counter

import cv2
import numpy as np

DEVICE = os.environ.get("GESTURE_DEVICE", "/dev/deepCamera")
MODEL = os.environ.get("GESTURE_MODEL", "/root/~/aibox_project/models/gesture_recognizer.task")
CMD_FILE = "/tmp/sorting_cmd"
STATUS_FILE = "/tmp/gesture_status.json"
PREVIEW_FILE = "/tmp/gesture_frame.jpg"
PREVIEW_TMP = "/tmp/gesture_frame.tmp.jpg"
LOG_FILE = "/tmp/gesture.log"
EVERY_N = 2            # 每 2 帧识别一次，省 CPU
CONF_MIN = 0.60
NEED = 3               # 5 帧里 3 帧相同才触发
WINDOW = 5
COOLDOWN = 2.5

# 手势 -> 指令（None = 忽略）
GESTURE_CMD = {
    "Victory":      ("start",  "开始分拣"),
    "Open_Palm":    ("stop",   "停止分拣"),
    "Closed_Fist":  ("pause",  "暂停分拣"),
    "Pointing_Up":  ("single", "单次分拣"),
    "Thumb_Up":     ("resume", "继续分拣"),
    "Thumb_Down":   ("stop",   "急停"),
    "ILoveYou":     None,
}


def log(msg):
    line = "%s  %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def save_preview(frame, label, score):
    """把带手势文字的当前画面存成 jpg，供主界面小窗显示。"""
    try:
        disp = frame.copy()
        text = ("%s %.0f%%" % (label, score * 100)) if label else "no gesture"
        color = (0, 255, 0) if label else (200, 200, 200)
        cv2.putText(disp, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
        cv2.putText(disp, "deepCamera " + time.strftime("%H:%M:%S"), (8, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.imwrite(PREVIEW_TMP, disp)
        os.replace(PREVIEW_TMP, PREVIEW_FILE)
    except Exception:
        pass


def send_cmd(text):
    try:
        with open(CMD_FILE, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        log("[Gesture] -> cmd: %s" % text)
    except Exception as exc:
        log("[Gesture] 写指令失败: %s" % exc)


def main():
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
    except Exception as exc:
        log("[Gesture] mediapipe 不可用: %s" % exc)
        return
    if not os.path.exists(MODEL):
        log("[Gesture] 模型不存在: %s" % MODEL)
        return

    opts = vision.GestureRecognizerOptions(
        base_options=mpp.BaseOptions(model_asset_path=MODEL), num_hands=2)
    rec = vision.GestureRecognizer.create_from_options(opts)

    cap = cv2.VideoCapture(DEVICE)
    if not cap.isOpened():
        log("[Gesture] 打不开摄像头 %s" % DEVICE)
        return
    log("[Gesture] 已启动，摄像头 %s，模型 %s" % (DEVICE, os.path.basename(MODEL)))

    hist = deque(maxlen=WINDOW)
    last_cmd = ""
    last_t = 0.0
    last_label, last_score = "", 0.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        i += 1
        if i % EVERY_N:
            save_preview(frame, last_label, last_score)
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        try:
            res = rec.recognize(img)
        except Exception:
            continue
        label, score = None, 0.0
        if res.gestures and res.gestures[0]:
            label = res.gestures[0][0].category_name
            score = float(res.gestures[0][0].score)
        hist.append(label if score >= CONF_MIN else None)

        if label and label != "None" and score >= CONF_MIN:
            last_label, last_score = label, score
            try:
                with open(STATUS_FILE, "w", encoding="utf-8") as f:
                    json.dump({"label": label, "score": score, "ts": time.time()}, f)
            except Exception:
                pass
        cnt = Counter(h for h in hist if h)
        if cnt:
            top, n = cnt.most_common(1)[0]
            if n >= NEED and top in GESTURE_CMD and (top != last_cmd or time.time() - last_t > 4.0):
                item = GESTURE_CMD[top]
                if item:
                    if time.time() - last_t >= COOLDOWN:
                        send_cmd(item[0])
                        log("[Gesture] 识别到 %s (%.2f) -> %s" % (top, score, item[1]))
                        last_cmd, last_t = top, time.time()
                    hist.clear()
        save_preview(frame, last_label, last_score)


if __name__ == "__main__":
    main()
