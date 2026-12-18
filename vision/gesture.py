# -*- coding: utf-8 -*-
"""
手势识别：数字 1 / OK

方案：在固定 ROI 内做 3 分类（background / one / ok），连续多帧投票后触发。
模型由 train_gesture.py 训练，输出到 models/gesture/。
没有模型时自动降级为不可用，不影响主流程。
"""
import json
import os
import time

import cv2
import numpy as np

import config


def _load_infer(model_dir, use_gpu=True, log=None):
    """建推理器。要 GPU 但建不起来（没装 CUDA 版、驱动不对）时退回 CPU，而不是让手势功能整个关掉。"""
    from paddle.inference import Config, create_predictor

    def create(gpu):
        cfg = Config(os.path.join(model_dir, "model.pdmodel"),
                     os.path.join(model_dir, "model.pdiparams"))
        cfg.disable_glog_info()
        cfg.switch_ir_optim(True)
        cfg.enable_memory_optim()
        if gpu:
            cfg.enable_use_gpu(128, 0)
        else:
            cfg.disable_gpu()
        predictor = create_predictor(cfg)
        if predictor is None:
            raise RuntimeError("create_predictor 返回空")
        return predictor

    if use_gpu:
        try:
            return create(True)
        except Exception as exc:
            if log:
                log("[Gesture] GPU 初始化失败，改用 CPU: %s" % exc)
    return create(False)


class GestureRecognizer:
    def __init__(self, model_dir=None, use_gpu=True, logger=print):
        self.model_dir = model_dir or config.GESTURE_MODEL_DIR
        self.log = logger
        self.available = False
        self.labels = ["background", "one", "ok"]
        self.size = (224, 224)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.predictor = None
        try:
            with open(os.path.join(self.model_dir, "config.json"), encoding="utf-8") as f:
                meta = json.load(f)
            self.labels = meta.get("labels", self.labels)
            self.size = tuple(meta.get("size", self.size))
            self._load(use_gpu)
            self.available = True
            self.log("[Gesture] 模型已加载: %s" % self.labels)
        except Exception as exc:
            self.log("[Gesture] 未加载手势模型（%s），手势功能关闭" % exc)

    def _load(self, use_gpu):
        self.predictor = _load_infer(self.model_dir, use_gpu, self.log)
        self.input_names = self.predictor.get_input_names()
        self.output_names = self.predictor.get_output_names()

    def _preprocess(self, img):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.size, interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        return np.ascontiguousarray(img.transpose(2, 0, 1)[None, ...])

    def predict(self, frame, roi=None):
        """返回 (label, prob)；roi 为归一化 (x1,y1,x2,y2)。"""
        if not self.available:
            return None, 0.0
        roi = roi or config.GESTURE_ROI
        h, w = frame.shape[:2]
        x1, y1 = int(roi[0] * w), int(roi[1] * h)
        x2, y2 = int(roi[2] * w), int(roi[3] * h)
        crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size == 0:
            return None, 0.0
        data = self._preprocess(crop)
        for name in self.input_names:
            self.predictor.get_input_handle(name).copy_from_cpu(data)
        self.predictor.run()
        out = np.asarray(self.predictor.get_output_handle(self.output_names[0]).copy_to_cpu())
        prob = out.reshape(-1)
        if prob.size != len(self.labels):
            return None, 0.0
        idx = int(np.argmax(prob))
        return self.labels[idx], float(prob[idx])


class GestureVoter:
    """连续多帧投票，避免单帧误触发。"""

    def __init__(self, window=5, need=4, cooldown=3.0):
        self.window = window
        self.need = need
        self.cooldown = cooldown
        self.buf = []
        self.last_fire = 0.0
        self.last_label = None

    def push(self, label, prob):
        if label is None:
            return None
        self.buf.append(label)
        if len(self.buf) > self.window:
            self.buf.pop(0)
        if label in ("one", "ok") and self.buf.count(label) >= self.need:
            now = time.time()
            if label != self.last_label and now - self.last_fire > self.cooldown:
                self.last_fire = now
                self.last_label = label
                self.buf = []
                return {"name": label, "conf": prob}
        if label == "background":
            self.last_label = None
        return None
