#!/bin/bash
# 安装 flash-attn 2.8.3（需要 nvcc/CUDA Toolkit；torch 2.8.0+cu126 已就位）
# 失败不影响运行：脚本保持 sdpa 也能正常出结果。
set -e
export PATH=/home/dujing/miniconda3/bin:$PATH
PIP=/home/dujing/miniconda3/envs/fireredtts3/bin/pip
PY=/home/dujing/miniconda3/envs/fireredtts3/bin/python

$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
command -v nvcc >/dev/null 2>&1 || {
  echo "WARN: 未找到 nvcc —— sdist 编译需要 CUDA Toolkit（装与 cu126 匹配的 nvcc，或改用预编译 wheel）"
}

$PIP install flash-attn==2.8.3
$PY -c "from flash_attn import flash_attn_func; print('flash_attn OK')"
