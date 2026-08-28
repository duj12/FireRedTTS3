#!/bin/bash
# 创建 fireredtts3 conda 环境并安装 FireRedTTS3 依赖
set -x
export PATH=/home/dujing/miniconda3/bin:$PATH
conda create -n fireredtts3 python=3.11 -y
PY=/home/dujing/miniconda3/envs/fireredtts3/bin/python
PIP=/home/dujing/miniconda3/envs/fireredtts3/bin/pip
$PIP install -U pip
# 核心依赖（与 FireRedTTS3 requirements.txt 对齐；wetext 用 WeTextProcessing）
$PIP install torch==2.8.0 torchaudio==2.8.0 torchcodec==0.7.0 flash_attn==2.8.3 transformers==5.6.2 einops==0.8.2 dotenv regex fasttext faster-whisper
# 附加：modelscope（模型/VAD下载）、websockets（ASR）、WeTextProcessing（wetext 前端）
$PIP install modelscope websockets WeTextProcessing
echo ENV_SETUP_DONE
