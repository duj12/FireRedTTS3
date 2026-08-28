"""把 on-disk 检查点 config.json 的 attn_implementation 改为 flash_attention_2。

用途：fireredtts3_base 走 from_pretrained，实际注意力实现由
pretrained_models/fireredtts3_base/config.json 决定（非源码 dict）。
安装 flash_attn 后运行本脚本，即可让 base LLM 也走 flash attention。
若 config 里本就没有该字段，会自动补上。幂等。
"""
import glob
import json
import os

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrained_models")
patched = []
for p in glob.glob(os.path.join(BASE, "**", "config.json"), recursive=True):
    with open(p, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("attn_implementation") != "flash_attention_2":
        cfg["attn_implementation"] = "flash_attention_2"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        patched.append(p)
print("patched:", patched or "nothing (all already flash_attention_2)")
