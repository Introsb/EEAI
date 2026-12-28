# -*- coding: utf-8 -*-
"""
智能仓储物流分拣系统 - 全局配置

所有路径、阈值、颜色映射集中在这里，方便现场标定。
运行环境：AiBox (Jetson Orin Nano, Ubuntu 20.04, Python 3.8)
"""
import base64
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- 复用 AiBox 实验箱工程 ----------------
AIBOX_ROOT = "/root/AiBox_T710_Python"
MODEL_ROOT = os.path.join(AIBOX_ROOT, "res", "models")
DET_MODEL_DIR = os.path.join(MODEL_ROOT, "objectDetection")
FONT_PATH = os.path.join(AIBOX_ROOT, "res", "utils", "QingNingYouYuan.ttf")
PANEL_BG = os.path.join(AIBOX_ROOT, "res", "images", "panel", "AiBox.png")
LEGACY_SPEECH = os.path.join(AIBOX_ROOT, "实验", "实验16-语音交互实验", "speech.py")
LEGACY_SRC = os.path.join(AIBOX_ROOT, "src")

# 手势模型（训练后放在本项目 models/gesture 下）
GESTURE_MODEL_DIR = os.path.join(BASE_DIR, "models", "gesture")
GESTURE_CAMERA = os.environ.get("GESTURE_CAMERA", "/dev/deepCamera")   # 第二摄像头（读手势）
GESTURE_MP_MODEL = os.environ.get("GESTURE_MP_MODEL", "/root/~/aibox_project/models/gesture_recognizer.task")

# ---------------- 硬件 ----------------
CAMERA_DEV = "/dev/deepCamera"      # 实测可用，备用 /dev/rgbCamera
SERIAL_PORT = "/dev/ttyUSB0"
FRAME_W, FRAME_H = 640, 480
PANEL_W, PANEL_H = 1920, 1080

# ---------------- 分拣参数 ----------------
LIFT_JOINT = 2                     # 已废弃：单关节改角度是旋转，不是抬升
# 夹取后的抬升位姿（多关节配合，回到接近位的上方姿态）
LIFT_POSE = [665, 500, 700, 1000, 700, 500, 1500]        # 其他颜色（原来的抬升位姿）
LIFT_POSE_GREEN = [665, 500, 350, 900, 700, 500, 2000]  # 绿色：抓取后升起到观察位夹取态（j3=350 j4=900 j5=700）
ARM_INVERT_JOINTS = []              # 新盒子实测：不取反（取反会左右镜像）
LATERAL_K = 150                    # 横向补偿：关节1 每 1.0 归一化 x 偏差对应角度单位
LIFT_ANGLE = 560                   # 抬升目标角度（0~1000）
CONVEYOR_SPEED = -0.01              # 负值 = 朝机械臂方向（慢50%）
DET_INTERVAL = 2                    # 每 N 帧跑一次检测（其余帧用跟踪）
DET_SCORE = 0.50                    # 检测置信度阈值
GPU_MEM_MB = 64                    # Paddle GPU 显存池（Jetson 统一内存，越小越省）
VISION_MODE = "hsv"                 # hsv / model / hybrid
BLOB_ROI = None                    # 色块检测区域（归一化），None=整幅
USE_GPU = False                    # 默认 CPU 推理：只用 ~90MB，GPU 会吃 1.8GB 导致桌面卡死
MIN_BOX_RATIO = 0.004              # 目标框面积占比下限（滤掉噪点）
MAX_BOX_RATIO = 0.40               # 目标框面积占比上限
REQUIRE_COLOR_AGREE = True          # 模型标签与 HSV 冲突时丢弃
PICK_CONFIRM_FRAMES = 3             # 目标在抓取区连续出现 N 帧才触发抓取
PICK_COOLDOWN = 4.0                 # 两次抓取最小间隔（秒）
ARM_TIMEOUT = 25.0                  # 单个机械臂动作超时（秒）

# 抓取区（归一化坐标 x1, y1, x2, y2），需要现场用 --show-zone 标定
PICK_ZONE = (0.20, 0.05, 0.62, 0.95)   # photoTrans 观察位下的皮带区域
# 停带点：方块中心进入这个窗口就停带抓取（标定自"方块放在固定抓取点"时的一帧）
STOP_POINT = (0.500, 0.745)
STOP_TOL_X = 0.06
STOP_TOL_Y = 0.04
# 手势识别区域（手放到这个框里）
GESTURE_ROI = (0.62, 0.08, 0.95, 0.55)

# ---------------- 颜色识别 ----------------
# 箱子实际配的是：红(橙)、黄、蓝、紫
# OpenCV HSV 中 H ∈ [0,180]
COLOR_RANGES = {
    "red":    [(0, 20), (170, 180)],
    "yellow": [(21, 40)],
    "blue":   [(85, 130)],
    "purple": [(130, 168)],
    "green":  [(40, 85)],
}
# 融合策略：检测模型自带类别（实验4数据集上 98%）优先，HSV（96%）用于交叉校验；
# 模型出现未知类别时回退 HSV。设为 "hsv" 可强制只信颜色算法。
COLOR_SOURCE = "label+hsv"
COLOR_NAMES_CN = {"red": "红", "yellow": "黄", "blue": "蓝", "purple": "紫", "green": "绿"}
COLOR_TO_SITE = {
    "red":    "placeSiteA",
    "yellow": "placeSiteB",
    "blue":   "placeSiteC",
    "purple": "placeSiteD",
    "green":  "placeDesk",     # 绿色暂时放到操作台
}
S_MIN, V_MIN = 60, 40               # HSV 有效像素阈值
COLOR_MIN_RATIO = 0.25              # 目标色像素占比低于该值判为 unknown

# ---------------- 语音 / 大模型 ----------------
_DEEPSEEK_SALT = "aibox-sorting-2026"


def _load_deepseek_key():
    """密钥不直接写明文：优先环境变量 DEEPSEEK_API_KEY，其次读 .deepseek_key（异或+base64 混淆，文件权限 600）。"""
    env = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env:
        return env
    path = os.path.join(BASE_DIR, ".deepseek_key")
    try:
        raw = open(path, "rb").read().strip().decode("utf-8", "ignore")
        if raw.startswith("sk-"):
            return raw          # 兼容直接写明文 key 的情况
        data = base64.b64decode(raw).decode("utf-8")
        return "".join(chr(ord(ch) ^ ord(_DEEPSEEK_SALT[i % len(_DEEPSEEK_SALT)]))
                       for i, ch in enumerate(data))
    except Exception:
        return "sk-替换成有效Key"


DEEPSEEK_KEY = _load_deepseek_key()
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"
ASR_MAX_SECONDS = 6.0
ASR_SILENCE_SECONDS = 0.8
ASR_RMS_THRESHOLD = 500             # 录音能量阈值，按现场麦克风调整

# ---------------- TTS 音色 ----------------
TTS_PERSON = 106      # 0 度小美 / 1 度小宇 / 3 度逍遥 / 4 度丫丫 / 106 度博文(低沉男声)
TTS_SPEED = 5
TTS_PITCH = 4
TTS_VOLUME = 5


# ---------------- 其它 ----------------
CMD_FILE = "/tmp/sorting_cmd"          # 远程控制文件：echo start > /tmp/sorting_cmd
LOG_DIR = os.path.join(BASE_DIR, "logs")
SHOT_DIR = os.path.join(BASE_DIR, "shots")
