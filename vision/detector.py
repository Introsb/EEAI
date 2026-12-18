# -*- coding: utf-8 -*-
"""
PicoDet 推理封装（Paddle Inference）

与实验箱自带的 tools/objectDetection.py 相比：
- 去掉"猜测坐标编码"的模糊逻辑，按导出模型的标准输出 (N,6) 解析
- 模型输出坐标已在原图坐标系（用实验4标注集验证）
- 只做推理，不做颜色判断（颜色交给 color.py 的 HSV 算法）
"""
import os

import cv2
import numpy as np
import yaml
from paddle.inference import Config, create_predictor


class Detector:
    def __init__(self, model_dir, use_gpu=True, score_threshold=0.4, logger=print):
        self.model_dir = model_dir
        self.score_threshold = score_threshold
        self.log = logger
        cfg_path = os.path.join(model_dir, "infer_cfg.yml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.labels = self.cfg.get("label_list", [])
        self._parse_preprocess()
        self.predictor = self._build(use_gpu)
        self.input_names = self.predictor.get_input_names()
        self.output_names = self.predictor.get_output_names()
        self.log("[Detector] 加载 %s, 类别=%s" % (model_dir, self.labels))

    # ---------------- 初始化 ----------------
    def _parse_preprocess(self):
        self.target_size = (320, 320)          # (w, h)
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        for op in self.cfg.get("Preprocess", []):
            kind = op.get("type")
            if kind == "Resize":
                size = op.get("target_size", [320, 320])
                self.target_size = tuple(size) if isinstance(size, (list, tuple)) else (size, size)
            elif kind == "NormalizeImage":
                self.mean = op.get("mean", self.mean)
                self.std = op.get("std", self.std)

    def _build(self, use_gpu):
        """建推理器。要 GPU 但建不起来（没装 CUDA 版、驱动不对）时退回 CPU，而不是让程序起不来。"""
        gpu_mem = getattr(__import__("config"), "GPU_MEM_MB", 64)

        def create(gpu):
            cfg = Config(os.path.join(self.model_dir, "model.pdmodel"),
                         os.path.join(self.model_dir, "model.pdiparams"))
            cfg.disable_glog_info()
            cfg.switch_ir_optim(True)
            cfg.enable_memory_optim()
            if gpu:
                cfg.enable_use_gpu(gpu_mem, 0)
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
                self.log("[Detector] GPU 不可用，改用 CPU: %s" % exc)
        return create(False)

    # ---------------- 推理 ----------------
    def preprocess(self, frame):
        h, w = frame.shape[:2]
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        img = (img - np.array(self.mean, dtype=np.float32)) / np.array(self.std, dtype=np.float32)
        img = img.transpose(2, 0, 1)[None, ...]
        scale = np.array([[self.target_size[1] / h, self.target_size[0] / w]], dtype=np.float32)
        return {"image": np.ascontiguousarray(img), "scale_factor": scale}

    def predict(self, frame):
        """返回 [{'label','score','box':(x1,y1,x2,y2)}]"""
        inputs = self.preprocess(frame)
        for name in self.input_names:
            if name in inputs:
                self.predictor.get_input_handle(name).copy_from_cpu(inputs[name])
        self.predictor.run()
        raw = self.predictor.get_output_handle(self.output_names[0]).copy_to_cpu()
        raw = np.asarray(raw)
        if raw.ndim == 3:
            raw = raw[0]
        if raw.size == 0:
            return []
        results = []
        for row in raw:
            if row.size < 6:
                continue
            cls_id, score = int(row[0]), float(row[1])
            if score < self.score_threshold:
                continue
            x1, y1, x2, y2 = [float(v) for v in row[2:6]]
            h, w = frame.shape[:2]
            x1, x2 = max(0.0, min(x1, w - 1)), max(0.0, min(x2, w - 1))
            y1, y2 = max(0.0, min(y1, h - 1)), max(0.0, min(y2, h - 1))
            if x2 <= x1 or y2 <= y1:
                continue
            label = self.labels[cls_id] if 0 <= cls_id < len(self.labels) else str(cls_id)
            results.append({"label": label, "score": score, "box": (x1, y1, x2, y2)})
        return results

    def warmup(self, frame):
        self.predict(frame)
