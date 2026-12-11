# -*- coding: utf-8 -*-
"""
串口只读联调：只打开串口、发心跳、读传感器，不下发任何机械臂动作。
用法（AiBox root）：python3 tests/test_uart_readonly.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from control.arm import ArmController  # noqa: E402


def main():
    arm = ArmController(dry_run=False)
    if not arm.connect():
        print("串口打开失败")
        return 1
    try:
        for i in range(6):
            time.sleep(0.5)
            s = arm.sensors()
            print("t=%.1fs connect=%s rangeLaser=%s temp=%.1f humi=%.0f illume=%s co2=%s" % (
                (i + 1) * 0.5, s["connect"], s["rangeLaser"], s["temp"],
                s["humi"], s["illume"], s["co2"]), flush=True)
    finally:
        arm.close()
    print("串口只读测试结束（未发送任何机械臂动作）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
