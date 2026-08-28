#!/bin/bash
# FireRedTTS3 语音克隆推理启动脚本（远程）
set -e
cd "$(dirname "$0")"
PY=/home/dujing/miniconda3/envs/fireredtts3/bin/python
if [ "$1" == "sanity" ]; then
  exec $PY run_fireredtts3_vc.py --sanity
else
  exec $PY run_fireredtts3_vc.py
fi
