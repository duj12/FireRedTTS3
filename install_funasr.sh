#!/bin/bash
# 在 fireredtts3 环境安装 funasr，用于 fsmn-vad（modelscope 托管）
set -e
export PATH=/home/dujing/miniconda3/bin:$PATH
PIP=/home/dujing/miniconda3/envs/fireredtts3/bin/pip
PY=/home/dujing/miniconda3/envs/fireredtts3/bin/python

$PIP install -U funasr        # torch/torchaudio 2.8.0 已满足依赖，不会被覆盖

$PY - <<'EOF'
from funasr import AutoModel
import numpy as np
m = AutoModel(model="damo/speech_fsmn_vad_zh-cn-16k-common-pytorch",
              model_revision="v2.0.4", device="cpu", disable_pbar=True)
r = m.generate(input=np.zeros(16000, dtype=np.float32), disable_pbar=True)
print("funasr VAD OK, sample result:", r)
EOF
