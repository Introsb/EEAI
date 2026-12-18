# -*- coding: utf-8 -*-
"""
训练手势分类模型：background / one / ok

数据来自实验箱工程里已有的 VOC 标注：
  src/tools/one/{Images,Annotations}   数字 1
  src/tools/ok/{Images,Annotations}    OK

输出：models/gesture/{model.pdmodel, model.pdiparams, config.json}
用法（AiBox 上，root）：
  python3 train_gesture.py --epochs 20
"""
import argparse
import glob
import json
import os
import random
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import paddle
from paddle import nn
from paddle.io import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

SIZE = 160
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
LABELS = ["background", "one", "ok"]


def _boxes(xml_path):
    root = ET.parse(xml_path).getroot()
    out = []
    for o in root.iter("object"):
        b = o.find("bndbox")
        out.append(tuple(float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")))
    return out


def _crop(frame, box, expand=0.25):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2 = x1 - w * expand, x2 + w * expand
    y1, y2 = y1 - h * expand, y2 + h * expand
    H, W = frame.shape[:2]
    x1, y1 = int(max(0, x1)), int(max(0, y1))
    x2, y2 = int(min(W, x2)), int(min(H, y2))
    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    return cv2.resize(patch, (SIZE, SIZE))


def _rand_bg(frame):
    H, W = frame.shape[:2]
    w = random.randint(80, min(280, W))
    h = random.randint(80, min(280, H))
    x = random.randint(0, W - w)
    y = random.randint(0, H - h)
    patch = frame[y:y + h, x:x + w]
    if patch.size == 0:
        return None
    return cv2.resize(patch, (SIZE, SIZE))


def build_index(root):
    """只建索引，不预加载图片，避免 OOM。"""
    items = []
    for cls_name, folder in [("one", "one"), ("ok", "ok")]:
        base = os.path.join(root, "src", "tools", folder)
        for path in sorted(glob.glob(os.path.join(base, "Images", "*.jpg"))):
            xml = os.path.join(base, "Annotations",
                               os.path.splitext(os.path.basename(path))[0] + ".xml")
            if not os.path.exists(xml):
                continue
            for b in _boxes(xml):
                items.append({"path": path, "box": b, "label": LABELS.index(cls_name)})
            items.append({"path": path, "box": None, "label": 0})

    extra = os.path.join(config.AIBOX_ROOT, "src", "tools", "four_colors_run", "four_colors", "Images")
    if os.path.isdir(extra):
        for p in sorted(glob.glob(os.path.join(extra, "*.jpg")))[:150]:
            items.append({"path": p, "box": None, "label": 0})

    counts = [0, 0, 0]
    for it in items:
        counts[it["label"]] += 1
    print("样本索引 %d 条，分布 background=%d one=%d ok=%d" % (len(items), *counts))
    return items


class GestureDataset(Dataset):
    def __init__(self, items, train=True):
        self.items = items
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        frame = cv2.imread(it["path"])
        if frame is None:
            frame = np.zeros((SIZE, SIZE, 3), np.uint8)
        img = _crop(frame, it["box"]) if it["box"] else _rand_bg(frame)
        if img is None:
            img = np.zeros((SIZE, SIZE, 3), np.uint8)
        if self.train:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)
            scale = random.uniform(0.85, 1.0)
            h = int(SIZE * scale)
            y0 = random.randint(0, SIZE - h)
            x0 = random.randint(0, SIZE - h)
            img = cv2.resize(img[y0:y0 + h, x0:x0 + h], (SIZE, SIZE))
            img = np.clip(img.astype(np.float32) * random.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        return img.transpose(2, 0, 1), it["label"]


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for x, y in loader:
        pred = paddle.argmax(model(x), axis=1)
        correct += int((pred == y).astype("int64").sum())
        total += len(y)
    model.train()
    return correct / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=config.GESTURE_MODEL_DIR)
    args = ap.parse_args()

    paddle.set_device("gpu" if paddle.is_compiled_with_cuda() else "cpu")
    print("device:", paddle.get_device(), flush=True)

    items = build_index(config.AIBOX_ROOT)
    random.Random(0).shuffle(items)
    split = int(len(items) * 0.85)
    train_loader = DataLoader(GestureDataset(items[:split], True), batch_size=args.batch,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(GestureDataset(items[split:], False), batch_size=args.batch,
                            shuffle=False, num_workers=0)

    try:
        model = paddle.vision.models.mobilenet_v3_small(pretrained=True, num_classes=3)
    except Exception as exc:
        print("预训练权重不可用，从零训练:", exc)
        model = paddle.vision.models.mobilenet_v3_small(pretrained=False, num_classes=3)

    loss_fn = nn.CrossEntropyLoss()
    scheduler = paddle.optimizer.lr.CosineAnnealingDecay(args.lr, args.epochs)
    opt = paddle.optimizer.Adam(learning_rate=scheduler, parameters=model.parameters())

    os.makedirs(args.out, exist_ok=True)     # 先建好目录：下面每个 epoch 都要往里存 checkpoint
    best, best_state = 0.0, None
    for epoch in range(args.epochs):
        model.train()
        total_loss, steps = 0.0, 0
        for bx, by in train_loader:
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()
            opt.clear_grad()
            total_loss += float(loss)
            steps += 1
        scheduler.step()
        acc = evaluate(model, val_loader)
        print("epoch %02d  loss=%.3f  val_acc=%.3f" % (epoch + 1, total_loss / max(1, steps), acc), flush=True)
        if acc >= best:
            best = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            paddle.save(model.state_dict(), os.path.join(args.out, "best.pdparams"))

    if best_state:
        model.set_state_dict(best_state)
    model.eval()
    paddle.jit.save(model, os.path.join(args.out, "model"),
                    input_spec=[paddle.static.InputSpec(shape=[None, 3, SIZE, SIZE], dtype="float32")])
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"labels": LABELS, "size": [SIZE, SIZE], "val_acc": best}, f, ensure_ascii=False)
    print("已导出到 %s（最佳验证准确率 %.3f）" % (args.out, best))


if __name__ == "__main__":
    main()
