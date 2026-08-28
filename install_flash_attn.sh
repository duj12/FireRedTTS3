#!/bin/bash
# 安装 flash-attn 2.9.x（需要与 torch 的 CUDA 版本匹配的 nvcc）。
#
# 背景：远程系统 nvcc = CUDA 13.0（/usr/local/cuda），但 torch 默认装的是 cu128。
# flash-attn 源码编译时 torch.cpp_extension 检测到 nvcc 版本(13.0) != torch 编译版本(12.8) 即报错。
# 解法：把 torch 换成 cu130（与系统 nvcc 13.0 匹配），再编译 flash-attn。
set -e
export PATH=/home/dujing/miniconda3/bin:$PATH
PIP=/home/dujing/miniconda3/envs/fireredtts3/bin/pip
PY=/home/dujing/miniconda3/envs/fireredtts3/bin/python

echo "=== 当前 torch ==="
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

echo "=== 1) 把 torch/torchaudio 重装为 cu130（与系统 nvcc 13.0 匹配）==="
$PIP install torch==2.9.0+cu130 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu130

echo "=== 2) 确认 nvcc 可用 ==="
command -v nvcc >/dev/null 2>&1 || {
  echo "nvcc 不在 PATH，设置 CUDA_HOME=/usr/local/cuda"
  export CUDA_HOME=/usr/local/cuda
  export PATH=/usr/local/cuda/bin:$PATH
}
nvcc --version | tail -2

echo "=== 3) 编译安装 flash-attn ==="
# 指定 RTX 3090 的 compute capability，避免默认探测
export TORCH_CUDA_ARCH_LIST="8.6"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
$PIP install flash-attn --no-build-isolation

echo "=== 4) 自检 ==="
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
$PY -c "from flash_attn import flash_attn_func; print('flash_attn OK')"
