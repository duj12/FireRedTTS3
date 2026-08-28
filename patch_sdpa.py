"""如果 flash_attn 不可用，把 FireRedTTS3BaseCore 的 Qwen3 注意力实现改为 sdpa。

用法: 在 fireredtts3/llm/fireredtts3_base.py 顶部 import 本模块即可。
即: python -c "import patch_sdpa" 或在脚本中 import。
"""
import re

_P = "fireredtts3/llm/fireredtts3_base.py"
try:
    with open(_P, "r", encoding="utf-8") as f:
        src = f.read()
    new = src.replace('"attn_implementation": "flash_attention_2"',
                      '"attn_implementation": "sdpa"')
    if new != src:
        with open(_P, "w", encoding="utf-8") as f:
            f.write(new)
        print("PATCHED attn_implementation -> sdpa in", _P)
    else:
        print("No change needed (already sdpa or pattern not found)")
except Exception as e:
    print("PATCH_FAILED:", e)
