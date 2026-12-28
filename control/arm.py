# -*- coding: utf-8 -*-
"""
机械臂 / 传送带 / 传感器 封装

直接复用实验箱的 lib/uart.py（0x42 帧协议），在其上做一层安全封装：
- 单执行器：忙时拒绝新动作
- 每个动作带超时
- 支持 dry-run（不接硬件也能跑完整流程）
"""
import json
import os
import sys
import time

import config

if config.LEGACY_SRC not in sys.path:
    sys.path.insert(0, config.LEGACY_SRC)

try:
    from lib.uart import Uart
except Exception as exc:  # 在 PC 上做纯逻辑测试时允许缺失
    Uart = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

# 每个动作的大致耗时（秒），仅 dry-run 模拟用
DRY_DURATION = {
    "stand": 2.0,
    "photoTrans": 3.0,
    "grapTransA": 5.0,
    "grapTransB": 5.0,
    "placeSiteA": 6.0,
    "placeSiteB": 6.0,
    "placeSiteC": 6.0,
    "placeSiteD": 6.0,
    "placeDesk": 6.0,
    "reset": 5.0,
}
# 动作下发后，下位机要过一小会儿才置"忙"；这期间读到的"不忙"不能当成动作已经做完
BUSY_GRACE = 0.3


class ArmController:
    def __init__(self, port=None, dry_run=False, speed=None, logger=print):
        self.port = port or config.SERIAL_PORT
        self.dry_run = dry_run
        self.speed = config.CONVEYOR_SPEED if speed is None else speed
        self.log = logger
        self.uart = None
        self._dry_busy_until = 0.0
        self._dry_action = None
        self.connected = False
        self.trans_cmd = 0.0

    # ---------------- 生命周期 ----------------
    def connect(self):
        if self.dry_run:
            self.connected = True
            self.log("[Arm] dry-run 模式，不打开串口")
            return True
        if Uart is None:
            self.log("[Arm] 无法导入 lib.uart: %s" % _IMPORT_ERROR)
            return False
        try:
            self.uart = Uart(self.port)
            self._install_io_patches(self.uart)
            self.uart.start()
        except Exception as exc:
            self.log("[Arm] 串口打开失败 %s: %s" % (self.port, exc))
            return False
        # 心跳线程：下位机 5s 收不到心跳会停止上传数据
        self.uart.startHeart()
        self.uart.transmitSysHeart()
        deadline = time.time() + 6.0
        while time.time() < deadline:
            if getattr(self.uart, "connect", False):
                break
            time.sleep(0.1)
        self.connected = bool(getattr(self.uart, "connect", False))
        self.log("[Arm] 串口 %s 连接%s" % (self.port, "成功" if self.connected else "失败（继续尝试）"))
        return True

    @staticmethod
    def _install_io_patches(u):
        """实验箱自带线程是 while 死循环，不 sleep，会占满 CPU/GIL。
        这里替换成带 yield 的版本，接收/心跳行为不变。"""
        def serial_loop():
            time.sleep(0.5)
            while u.running:
                try:
                    if u.serial.in_waiting > 0:
                        u.receiveHandle(u.serial.read(1))
                        continue
                except Exception:
                    pass
                time.sleep(0.002)

        def heart_loop():
            time.sleep(0.5)
            while u.running:
                try:
                    u.transmitSysHeart()
                except Exception:
                    pass
                time.sleep(0.2)

        u.serialThread = serial_loop
        u.heartThread = heart_loop

    def close(self):
        if self.dry_run:
            self.connected = False
            return
        if not self.uart:
            return
        try:
            self.uart.setTransSpeed(0.0)
            self.uart.setRelaySwitch(False, False, False)
        except Exception:
            pass
        try:
            self.uart.running = False
            for th in (getattr(self.uart, "thread", None), getattr(self.uart, "threadHeart", None)):
                if th:
                    th.join(timeout=2)
            if getattr(self.uart, "serial", None):
                self.uart.serial.close()
        except Exception as exc:
            self.log("[Arm] 关闭串口异常: %s" % exc)
        self.connected = False

    # ---------------- 传送带 ----------------
    def conveyor(self, on):
        speed = self.speed if on else 0.0
        if self.dry_run:
            self.log("[Arm] 传送带 -> %.2f" % speed)
            return True
        try:
            self.uart.setTransSpeed(speed)
            self.trans_cmd = speed
            return True
        except Exception as exc:
            self.log("[Arm] 传送带控制失败: %s" % exc)
            return False

    def belt_raw(self, speed):
        if self.dry_run:
            self.log("[Arm] 传送带 -> %.3f" % speed)
            return True
        try:
            self.uart.setTransSpeed(speed)
            self.trans_cmd = speed
            return True
        except Exception as exc:
            self.log("[Arm] 传送带控制失败: %s" % exc)
            return False

    # ---------------- 机械臂 ----------------
    def busy(self):
        if self.dry_run:
            return time.time() < self._dry_busy_until
        if not self.uart:
            return False
        try:
            return bool(self.uart.getArmActionsBusy())
        except Exception:
            return False

    GRAB_OFFSET_FILE = "/tmp/grab_offset.json"

    PHOTO_OFFSET_FILE = "/tmp/photo_offset.json"
    PHOTO_OFFSET_FILE_LOCAL = os.path.join(config.BASE_DIR, ".photo_offset.json")

    def _joint_offsets(self, *paths):
        for p in paths:
            if os.path.exists(p):
                try:
                    with open(p) as f:
                        return {int(k): int(v) for k, v in json.load(f).items()}
                except Exception:
                    pass
        return {}

    def photo_actions(self):
        """观察位动作组 + 关节偏移：可现场把机械臂摄像头往传送带方向伸/调平行。"""
        acts = [list(a) for a in self.uart.robotArm.actionPhotoTrans]
        offs = self._joint_offsets(self.PHOTO_OFFSET_FILE, self.PHOTO_OFFSET_FILE_LOCAL)
        if not offs:
            return None
        for j, delta in offs.items():
            if 1 <= j <= 6:
                for a in acts:
                    a[j - 1] = max(0, min(1000, a[j - 1] + delta))
        self.log("[Arm] 观察位偏移 %s" % offs)
        return tuple(tuple(a) for a in acts)

    def wait_belt_stopped(self, timeout=2.0, eps=0.002):
        """等传送带真正停稳（读下位机回传的带速），再落爪。"""
        if self.dry_run:
            return True
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                v = abs(float((self.sensors() or {}).get("transSpeed", 0) or 0))
                if v < eps:
                    return True
            except Exception:
                pass
            time.sleep(0.05)
        return False

    def grab_actions_for(self, dx_norm=0.0):
        """按横向偏差生成抓取动作组：关节1 基准 665 加上补偿。"""
        k = config.LATERAL_K
        try:
            import json
            if os.path.exists("/tmp/lateral.json"):
                with open("/tmp/lateral.json") as f:
                    k = float(json.load(f))
        except Exception:
            pass
        # 底座是关节6（关节1 是夹爪，不能动）
        base6 = max(0, min(1000, int(round(500 + k * dx_norm))))
        acts = [list(a) for a in self.uart.robotArm.actionGrapTransA]
        for a in acts:
            a[5] = base6
        # 叠加运行时关节偏移（/tmp/grab_offset.json）
        try:
            if os.path.exists(self.GRAB_OFFSET_FILE):
                with open(self.GRAB_OFFSET_FILE) as f:
                    offsets = {int(k2): int(v2) for k2, v2 in json.load(f).items()}
                for j, delta in offsets.items():
                    if 1 <= j <= 6:
                        for a in acts:
                            a[j - 1] = max(0, min(1000, a[j - 1] + delta))
                self.log("[Arm] 抓取偏移 %s" % offsets)
        except Exception:
            pass
        self.log("[Arm] 横向补偿 dx=%.3f -> 关节6=%d (k=%.0f)" % (dx_norm, base6, k))
        return tuple(tuple(a) for a in acts)

    def _grab_actions(self):
        """在预置 grapTransA 动作组上叠加关节偏移（运行时可通过 /tmp/grab_offset.json 调整）。"""
        acts = [list(a) for a in self.uart.robotArm.actionGrapTransA]
        offsets = {}
        try:
            if os.path.exists(self.GRAB_OFFSET_FILE):
                with open(self.GRAB_OFFSET_FILE) as f:
                    offsets = {int(k): int(v) for k, v in json.load(f).items()}
        except Exception:
            offsets = {}
        if not offsets:
            return None
        for j, delta in offsets.items():
            if 1 <= j <= 6:
                for a in acts:
                    a[j - 1] = max(0, min(1000, a[j - 1] + delta))
        self.log("[Arm] 抓取偏移 %s" % offsets)
        return tuple(tuple(a) for a in acts)

    def _apply_invert(self, actions):
        """按配置把指定关节角度取反（1000-原值），用于舵机方向相反的机械臂。"""
        inv = getattr(config, "ARM_INVERT_JOINTS", [])
        if not inv:
            return actions
        out = []
        for a in actions:
            a = list(a)
            for j in inv:
                if 1 <= int(j) <= 6:
                    a[int(j) - 1] = 1000 - int(a[int(j) - 1])
            out.append(tuple(a))
        return tuple(out)

    def arm(self, action, timeout=None, lift_pose=None):
        """执行一个动作组并等待结束。返回是否成功。"""
        timeout = config.ARM_TIMEOUT if timeout is None else timeout
        if self.busy():
            self.log("[Arm] 忙，拒绝动作 %s" % action)
            return False
        if self.dry_run:
            dur = DRY_DURATION.get(action, 4.0)
            self._dry_action = action
            self._dry_busy_until = time.time() + dur
            self.log("[Arm] dry-run 动作 %s (%.1fs)" % (action, dur))
            time.sleep(dur)          # 模拟真实动作的阻塞时间
            return True
        if not self.uart:
            self.log("[Arm] 串口未连接，无法执行动作 %s" % action)
            return False
        try:
            move_id = getattr(self.uart.robotArm.Movement, action)
        except AttributeError:
            self.log("[Arm] 未知动作 %s" % action)
            return False
        try:
            custom = None
            if action == "grapTransA":
                custom = self._grab_actions()
            elif action == "photoTrans":
                custom = self.photo_actions()
            preset = getattr(self.uart.robotArm, "action" + action[0].upper() + action[1:], None)
            if custom is not None:
                acts = self._apply_invert(custom)
            elif preset is not None:
                acts = self._apply_invert(preset)
            else:
                acts = None
            if acts is not None:
                if action == "grapTransA":
                    # 抓取和抬升合成一个动作组，保证夹住后一定先抬升再旋转底座
                    pose = tuple(lift_pose) if lift_pose is not None else tuple(config.LIFT_POSE)
                    acts = tuple(acts) + (pose,)
                self.uart.setArmActions(acts)
            else:
                self.uart.robotArmMoveit(move_id)
        except Exception as exc:
            self.log("[Arm] 动作 %s 下发失败: %s" % (action, exc))
            return False
        t_send = time.time()
        deadline = t_send + timeout
        while time.time() < deadline:
            if not self.busy() and time.time() - t_send >= BUSY_GRACE:
                return True
            time.sleep(0.05)
        self.log("[Arm] 动作 %s 超时" % action)
        return False

    def lift(self):
        """夹住后抬到"上方位姿"（多关节配合），再横移到放置位。"""
        pose = tuple(config.LIFT_POSE)
        if self.dry_run:
            self.log("[Arm] dry-run 抬升位姿 %s" % (pose,))
            time.sleep(1.2)
            return True
        if not self.uart:
            return False
        try:
            self.uart.setArmActions(self._apply_invert((pose,)))
            time.sleep(2.6)
            self.log("[Arm] 抬升到位 %s" % (pose,))
            return True
        except Exception as exc:
            self.log("[Arm] 抬升失败: %s" % exc)
            return False

    def pick_sequence(self, color, site):
        """抓取 -> 放置 的完整动作序列（阻塞）。"""
        ok = self.arm("grapTransA", timeout=config.ARM_TIMEOUT)
        if not ok:
            return False
        return self.arm(site, timeout=config.ARM_TIMEOUT)

    # ---------------- 传感器 ----------------
    def sensors(self):
        if self.dry_run or not self.uart:
            return {"connect": self.connected, "rangeLaser": 0, "temp": 0.0, "humi": 0.0,
                    "illume": 0, "adcMic": 0, "co2": 0, "tvoc": 0, "transSpeed": 0.0}
        s = self.uart.sensors
        return {
            "connect": bool(getattr(self.uart, "connect", False)),
            "rangeLaser": getattr(s, "rangeLaser", 0),
            "temp": getattr(s, "temp", 0.0),
            "humi": getattr(s, "humi", 0.0),
            "illume": getattr(s, "illume", 0),
            "adcMic": getattr(s, "adcMic", 0),
            "co2": getattr(s, "co2", 0),
            "tvoc": getattr(s, "tvoc", 0),
            "rangeRadar": getattr(s, "rangeRadar", 0),
            "transSpeed": getattr(s, "transSpeed", 0.0),
            "transSpeedCmd": getattr(self, "trans_cmd", 0.0),
        }
