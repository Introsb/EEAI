#!/bin/bash
# 智能仓储物流分拣系统启动脚本（必须 root：串口 /dev/ttyUSB0 与摄像头权限）
cd "$(dirname "$0")"
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/run/user/0/gdm/Xauthority}"
export PYTHONPATH=/usr/local/lib/python3.8/site-packages/:$PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
# 从本地文件读取 DeepSeek Key（该文件不提交到 git）
if [ -f ./.deepseek_key ] && [ -z "${DEEPSEEK_API_KEY:-}" ]; then
    export DEEPSEEK_API_KEY="$(tr -d "\r\n" < ./.deepseek_key)"
fi
export DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-}"
exec python3 -u app.py "$@"
