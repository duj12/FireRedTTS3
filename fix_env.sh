#!/bin/bash
# 补装 modelscope + websockets + wetext（轻量包，不用 WeTextProcessing/pynini）
set -x
PIP=/home/dujing/miniconda3/envs/fireredtts3/bin/pip
PY=/home/dujing/miniconda3/envs/fireredtts3/bin/python

# modelscope + websockets 已经下载完大部分，继续装
$PIP install modelscope websockets wetext
if [ $? -ne 0 ]; then
  echo "MODELSCOPE_OR_WETEXT_FAILED"
fi

$PY -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())"
$PY -c "import transformers; print('transformers', transformers.__version__)"
$PY -c "import modelscope; print('modelscope', modelscope.__version__)" 2>&1 | tail -1
$PY -c "import websockets; print('websockets', websockets.__version__)" 2>&1 | tail -1
$PY -c "import wetext; print('wetext OK')" 2>&1 | tail -1
echo FIX_ENV_DONE
