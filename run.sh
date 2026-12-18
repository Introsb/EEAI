#!/bin/bash
# 智能仓储物流分拣系统启动脚本（必须 root：串口 /dev/ttyUSB0 与摄像头权限）
cd "$(dirname "$0")"
export PYTHONPATH=/usr/local/lib/python3.8/site-packages/:$PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
export DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-}"
exec python3 -u app.py "$@"
