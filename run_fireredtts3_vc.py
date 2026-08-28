"""
FireRedTTS3 语音克隆批量推理脚本
复刻 lam_tts tests/lam_vc_test_main_stream_ttsa.py 的克隆样例：
  22×CN + 22×EN 参考音色，每个音色取不同的 15 条文本 => 330 + 330 = 660 条音频。
  音色 i（1-based）→ 文本 [(i-1)*15 : i*15]（CN/EN 各用文件前 330 行）。

用法:
  # dryrun：只打印每个音色分到的文本切片（验证切片，不推理）
  python run_fireredtts3_vc.py --dryrun

  # sanity（1 CN 音色 × 2 文本 + 1 EN 音色 × 1 文本，GPU 2）
  python run_fireredtts3_vc.py --sanity

  # 全量 660 条，6 个 GPU（2-7）并行
  python run_fireredtts3_vc.py --vad funasr --num_gpus 6

说明:
  - 参考音频处理参照 lam_tts VoiceClone_api.extract_speaker_vector:
      VAD(16k fsmn, 优先 funasr AutoModel, 失败回退纯torch能量VAD) 切句
      -> merge_short_segment(6~10s) -> 取末段作为 prompt 窗口
      -> ASR(192.168.88.101 websocket) 得到 prompt_text
  - 长文本分句与拼接使用 FireRedTTS3 generate(do_split=True) 内置
      split_paragraph(<=80 token) + cross-fade(50ms) 拼接。
  - 指标：每句打印生成耗时/音频时长/RTF，以及"首帧时延"
      （= 进入 generate 到第一句音频完整产出的时间，模型非流式）。
  - 多 GPU: multiprocessing 起 num_gpus 个进程，各绑一张 GPU，
      按全局任务序号 round-robin 分配。
  - 文件名含文本前 10 字，便于浏览：{ref_id}__textNN__{前10字}.wav
"""
import os
import sys
import re
import json
import time
import logging
import argparse
import asyncio
import multiprocessing

import numpy as np
import torch
import torchaudio

# 放在顶层 import，TimedFireRedTTS3 子类需要它
from fireredtts3.core import FireRedTTS3

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s.%(msecs)03d] %(process)d %(levelname)s [%(name)s.%(funcName)s:%(lineno)d] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fireredtts3_vc")

# --------------------------------------------------------------------------- #
# 路径常量
# --------------------------------------------------------------------------- #
CUR_DIR = os.path.dirname(os.path.abspath(__file__))
PRETRAINED_DIR = os.path.join(CUR_DIR, "pretrained_models")

REF_DIR = "/data/megastore/SHARE/TTS/ref_audios/test"
REF_CN = [f"{REF_DIR}/CN_{i}_30s.wav" for i in range(1, 23)]
REF_EN = [f"{REF_DIR}/EN_{i}_30s.wav" for i in range(1, 23)]

TEXT_CN = "/data/megastore/Projects/DuJing/code/lam_tts/tests/scripts/cntts_vc_text.txt"
TEXT_EN = "/data/megastore/Projects/DuJing/code/lam_tts/tests/scripts/entts_vc_text.txt"
TXT_PER_SPK = 15

OUTPUT_ROOT = os.path.join(CUR_DIR, "outputs", "fireredtts3_vc")

# lam_tts 的 ASR 服务（离线模式）
ASR_HOST = "192.168.88.101"
ASR_CN_PORT = 30961
ASR_EN_PORT = 32205
ASR_TIMEOUT = 60  # 单次识别超时(秒)

# FireRedTTS3 推理参数
SAMPLE_RATE = 24000
STOP_THRESHOLD = 0.5
N_TIMESTEPS = 10
INFERENCE_CFG = 2.0
SEED = 1234

# GPU 0/1 已被其他服务占用，只使用 GPU 2..7
PHYSICAL_GPUS = [2, 3, 4, 5, 6, 7]

# --- VAD: 优先 funasr fsmn-vad（modelscope 托管），失败回退纯 torch 能量 VAD ---
FSMN_VAD_MODEL = "damo/speech_fsmn_vad_zh-cn-16k-common-pytorch"
FSMN_VAD_REVISION = "v2.0.4"
VAD_BACKEND = None            # 进程内惰性决定："funasr" | "energy"
_FUNASR_VAD = None            # 惰性单例

# --- 文本切分 ---
# 每个音色 15 条，共 22 个音色 => CN/EN 各取文本文件前 330 行
TEXTS_PER_LANG = TXT_PER_SPK * len(REF_CN)   # 15 * 22 = 330


# --------------------------------------------------------------------------- #
# 1) VAD 合并（移植自 lam_tts/tts/VoiceClone_api.py）
# --------------------------------------------------------------------------- #
def merge_short_segment(vad_result, min_segment=6000, max_segment=10100):
    """合并过短的 VAD 段，并拆分超过 max_segment 的长段（单位毫秒）。"""
    if not vad_result:
        return []
    merged = [vad_result[0]]
    for current in vad_result[1:]:
        prev = merged[-1]
        prev_len = prev[1] - prev[0]
        if prev_len < min_segment:
            merged[-1] = [prev[0], current[1]]  # 短段并入 current
        else:
            merged.append(current)

    # 末段过短则并入倒数第二段
    if len(merged) >= 2 and (merged[-1][1] - merged[-1][0] < min_segment):
        merged[-2][1] = merged[-1][1]
        merged.pop()

    output = []
    for start, end in merged:
        if end - start > max_segment:  # 12s -> 2 段 6s
            mid = start + (end - start) // 2
            output.append([start, mid])
            output.append([mid, end])
        else:
            output.append([start, end])
    return output


# --------------------------------------------------------------------------- #
# 2) 参考音频处理：VAD 切句 -> 末段窗口 + ASR
# --------------------------------------------------------------------------- #
def _load_mono(path, sr=24000):
    wave, wave_sr = torchaudio.load(path)
    wave = wave[:1]  # 取声道 0
    if wave_sr != sr:
        wave = torchaudio.functional.resample(wave, wave_sr, sr)
    return wave, sr


def vad_segments(wave_24k, sr=24000):
    """对参考音频做基于能量的 VAD 切句，返回 [[s_ms, e_ms], ...]（已 merge）。

    纯 torch 实现，无额外依赖（不用 modelscope/funasr）。按 30ms 帧计算 RMS，
    能量低于阈值视为静音，连续静音超过 min_sil 则切分一句。之后用
    merge_short_segment 合并过短段、拆分超长段，与 lam_tts 逻辑一致。
    """
    wave = wave_24k.squeeze(0)  # [T]
    frame_len = int(sr * 0.030)  # 30ms
    hop = frame_len // 2
    n_frames = max(1, (wave.shape[0] - frame_len) // hop + 1)
    # 计算每帧 RMS
    frames = wave[:n_frames * hop + frame_len - hop].unfold(0, frame_len, hop)
    rms = torch.sqrt((frames ** 2).mean(dim=-1) + 1e-12)

    # 阈值：全局 RMS 的 0.1 倍（保守，避免把弱读切掉）
    thr = rms.max().item() * 0.1
    min_sil_frames = int(0.4 / (hop / sr))  # 0.4s 静音切分

    active = (rms > thr).tolist()
    segments = []
    start = None
    sil_count = 0
    for i, a in enumerate(active):
        if a and start is None:
            start = i
            sil_count = 0
        elif a:
            sil_count = 0
        elif start is not None:
            sil_count += 1
            if sil_count >= min_sil_frames:
                s_ms = int(start * hop / sr * 1000)
                e_ms = int(i * hop / sr * 1000)
                segments.append([s_ms, e_ms])
                start = None
                sil_count = 0
    if start is not None:
        s_ms = int(start * hop / sr * 1000)
        e_ms = int(len(active) * hop / sr * 1000)
        segments.append([s_ms, e_ms])

    if not segments:
        logger.warning("energy VAD found no segments, use whole audio")
        return []
    return merge_short_segment(segments, min_segment=6000, max_segment=10100)


def get_funasr_vad():
    """进程内惰性初始化 funasr AutoModel（16k fsmn-vad）。失败抛异常由上层回退。"""
    global _FUNASR_VAD
    if _FUNASR_VAD is None:
        from funasr import AutoModel
        _FUNASR_VAD = AutoModel(
            model=FSMN_VAD_MODEL,
            model_revision=FSMN_VAD_REVISION,
            device="cpu",          # 极小模型，CPU 足够，不占 GPU
            disable_pbar=True,     # 6 个 worker 会各打印进度条，关掉
        )
    return _FUNASR_VAD


def vad_segments_funasr(wave_16k):
    """funasr fsmn-vad：输入 16k mono float32 numpy（值域 [-1,1]），
    返回 [[s_ms, e_ms], ...]（已 merge_short_segment）。"""
    res = get_funasr_vad().generate(input=wave_16k, disable_pbar=True)
    # 返回形如 [{'key': ..., 'value': [[s_ms, e_ms], ...]}]
    # 防御式兼容 key/value 与 key/text 两种返回结构
    item = res[0]
    value = item.get("value") or item.get("text") or []
    segs = [[int(x[0]), int(x[1])] for x in value] if value else []
    if not segs:
        logger.warning("funasr VAD 未检出有效语音段, 使用整段参考音频")
        return []
    return merge_short_segment(segs, min_segment=6000, max_segment=10100)


def ensure_vad_backend(pref):
    """决定并使用哪个 VAD 后端；失败自动回退 energy。进程内调用一次。"""
    global VAD_BACKEND
    if VAD_BACKEND is not None:
        return VAD_BACKEND
    if pref == "funasr":
        try:
            vad = get_funasr_vad()   # 触发 import + modelscope 下载
            vad.generate(input=np.zeros(16000, dtype=np.float32), disable_pbar=True)  # 接口验证
            VAD_BACKEND = "funasr"
        except Exception as e:
            logger.warning(f"funasr VAD 初始化失败({e}), 回退 energy VAD")
            VAD_BACKEND = "energy"
    else:
        VAD_BACKEND = "energy"
    logger.info(f"VAD backend = {VAD_BACKEND}")
    return VAD_BACKEND


async def _asr_wave(host, port, wave_16k, mode="offline"):
    """通过 lam_tts websocket ASR 服务识别 16k float wave，返回文本。"""
    import websockets
    uri = f"ws://{host}:{port}"
    audio = (wave_16k * 32768).astype(np.int16)
    audio_bytes = audio.tobytes()
    # 协议参数与 ASR_client_api.py 一致
    chunk_size = [5, 10, 5]
    chunk_interval = 10
    stride = int(60 * chunk_size[1] / chunk_interval / 1000 * 16000 * 2)
    chunk_num = (len(audio_bytes) - 1) // stride + 1

    async with websockets.connect(uri, subprotocols=["binary"], ping_interval=None) as ws:
        msg = json.dumps({
            "mode": mode, "chunk_size": chunk_size,
            "chunk_interval": chunk_interval,
            "wav_name": "temp", "is_speaking": True,
            "hotwords": "", "itn": False,
            "vad_tail_sil": 800, "vad_max_len": 60000,
        })
        await ws.send(msg)
        if len(audio_bytes) == 0:
            await ws.send(json.dumps({"is_speaking": False}))
        else:
            for i in range(chunk_num):
                beg = i * stride
                await ws.send(audio_bytes[beg:beg + stride])
                if i == chunk_num - 1:
                    await ws.send(json.dumps({"is_speaking": False}))
        result = ""
        while True:
            message = await asyncio.wait_for(ws.recv(), timeout=ASR_TIMEOUT)
            meg = json.loads(message)
            if 'mode' not in meg:
                continue
            mode_ = meg['mode']
            if mode_ in ('offline', '2pass-offline'):
                result += meg["text"]
            is_final = meg.get("is_final", False)
            if is_final or mode_ == "offline":
                break
        return result.strip()


def run_asr(wave_24k, lang, sr=24000):
    """识别参考音频窗口文本。失败返回空串。"""
    try:
        wave_16k = torchaudio.functional.resample(wave_24k, sr, 16000).squeeze(0).numpy()
        port = ASR_CN_PORT if lang == "cn" else ASR_EN_PORT
        text = asyncio.run(_asr_wave(ASR_HOST, port, wave_16k))
        logger.info(f"ASR({lang}) -> {text!r}")
        return text
    except Exception as e:
        logger.warning(f"ASR failed ({lang}): {e}, fallback prompt_text=''")
        return ""


def process_reference_audio(ref_path, lang, vad_pipeline=None):
    """VAD 切句 -> 取末段作为 prompt 窗口 -> ASR。返回 (prompt_wave, sr, prompt_text)。

    优先 funasr fsmn-vad；失败/未装则回退纯 torch 能量 VAD。
    """
    wave, sr = _load_mono(ref_path, SAMPLE_RATE)
    segs = None
    if VAD_BACKEND == "funasr":
        try:
            wave_16k = torchaudio.functional.resample(wave, sr, 16000)
            segs = vad_segments_funasr(wave_16k.squeeze(0).numpy().astype(np.float32))
        except Exception as e:
            logger.warning(f"funasr VAD 执行失败({e}), 本进程回退 energy VAD")
            VAD_BACKEND = "energy"
    if segs is None:
        segs = vad_segments(wave, sr)                 # 纯 torch 能量 VAD
    if not segs:
        logger.warning(f"{os.path.basename(ref_path)}: VAD empty, use whole audio")
        prompt_wave = wave
    else:
        s_ms, e_ms = segs[-1]                         # 取最后一个干净语音段
        s = int(s_ms * sr / 1000)
        e = int(e_ms * sr / 1000)
        prompt_wave = wave[:, s:e]
    prompt_text = run_asr(prompt_wave, lang, sr)
    return prompt_wave, sr, prompt_text


# --------------------------------------------------------------------------- #
# 3) 文本加载
# --------------------------------------------------------------------------- #
def load_texts(path, n=15):
    texts = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            line = line.strip()
            if line:
                texts.append(line)
    return texts


def build_tasks():
    """每个音色取不同的 15 条文本：voice i（1-based）→ texts[(i-1)*15 : i*15]。

    - CN 文本文件 659 行，取前 330 行（22 音色 × 15）
    - EN 文本文件 1000 行，取前 330 行
    任务顺序 = CN 22 音色 × 15，再 EN 22 音色 × 15，共 660。
    """
    cn_texts = load_texts(TEXT_CN, TEXTS_PER_LANG)
    en_texts = load_texts(TEXT_EN, TEXTS_PER_LANG)
    if len(cn_texts) < TEXTS_PER_LANG:
        logger.error(f"CN 文本不足: 需要 {TEXTS_PER_LANG} 行, 实际 {len(cn_texts)}")
        sys.exit(1)
    if len(en_texts) < TEXTS_PER_LANG:
        logger.error(f"EN 文本不足: 需要 {TEXTS_PER_LANG} 行, 实际 {len(en_texts)}")
        sys.exit(1)

    tasks = []
    for i, ref in enumerate(REF_CN, start=1):           # i = 1..22
        rid = os.path.splitext(os.path.basename(ref))[0]
        slice_ = cn_texts[(i - 1) * TXT_PER_SPK: i * TXT_PER_SPK]
        for t_idx, text in enumerate(slice_, start=1):  # t_idx = 1..15
            tasks.append(("cn", rid, ref, t_idx, text))
    for i, ref in enumerate(REF_EN, start=1):
        rid = os.path.splitext(os.path.basename(ref))[0]
        slice_ = en_texts[(i - 1) * TXT_PER_SPK: i * TXT_PER_SPK]
        for t_idx, text in enumerate(slice_, start=1):
            tasks.append(("en", rid, ref, t_idx, text))
    return tasks


# --------------------------------------------------------------------------- #
# 4) 生成 + 保存
# --------------------------------------------------------------------------- #
def save_wav(out_path, audio, sr):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torchaudio.save(out_path, audio.cpu(), sr)


def text_preview(text, n=10):
    """文本前 n 个字符用于文件名：去掉 :：'"”/\\ 等难用符号，空白转下划线。"""
    s = re.sub(r"[:：'\"?“”/\\]", "", (text or "")[:n])
    s = re.sub(r"\s+", "_", s.strip())
    return s or "x"


def make_out_path(lang, ref_id, text_idx, text):
    sub = "cn_vc" if lang == "cn" else "en_vc"
    d = os.path.join(OUTPUT_ROOT, sub, ref_id)
    f = f"{ref_id}__text{text_idx:02d}__{text_preview(text)}.wav"
    return os.path.join(d, f)


class TimedFireRedTTS3(FireRedTTS3):
    """在 FireRedTTS3 上包一层逐句计时。

    core.FireRedTTS3.generate() 会循环调用 self._synthesize_one(...)；
    子类只覆写这一个入口即可拿到每句生成耗时，而不必改动 core.py。
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.sent_times = []                      # clone() 前重置

    def _synthesize_one(self, text, language, prompt_text,
                        prompt_audio, prompt_audio_sr, **kwargs):
        t0 = time.perf_counter()
        seg, seg_sr = super()._synthesize_one(
            text, language, prompt_text, prompt_audio, prompt_audio_sr, **kwargs)
        t1 = time.perf_counter()
        audio_secs = seg.shape[-1] / seg_sr if seg_sr else 0.0
        self.sent_times.append({
            "text": text,
            "gen_secs": t1 - t0,                  # 本句生成耗时
            "audio_secs": audio_secs,             # 本句音频时长
            "rtf": (t1 - t0) / audio_secs if audio_secs > 0 else 0.0,
            "t_end": t1,                          # 绝对完成时刻(用于首帧时延)
        })
        return seg, seg_sr


class VoiceCloner:
    def __init__(self, gpu_id=0):
        # CUDA_VISIBLE_DEVICES 已把物理卡映射为设备 0
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu_id))
        torch.cuda.set_device(0)
        self.tts = TimedFireRedTTS3(
            PRETRAINED_DIR,
            use_fasttext=True, use_llm_tn=False, use_wetext=True,
        )
        self._ref_cache = {}

    def ref_info(self, ref_path, lang):
        """参考音频信息按路径缓存（VAD+ASR 只做一次）。"""
        if ref_path not in self._ref_cache:
            self._ref_cache[ref_path] = process_reference_audio(ref_path, lang)
        return self._ref_cache[ref_path]

    def clone(self, lang, ref_path, text):
        t_ref0 = time.perf_counter()
        prompt_wave, sr, prompt_text = self.ref_info(ref_path, lang)
        t_ref = time.perf_counter() - t_ref0

        self.tts.sent_times = []
        t_gen0 = time.perf_counter()             # “文本发送”时刻
        gen_audio, gen_sr = self.tts.generate(
            text=text,
            language="Chinese" if lang == "cn" else "English",
            prompt_text=prompt_text,
            prompt_audio=prompt_wave,
            prompt_audio_sr=sr,
            stop_threshold=STOP_THRESHOLD,
            n_timesteps=N_TIMESTEPS,
            inference_cfg=INFERENCE_CFG,
            seed=SEED,
            do_split=True,
            token_max_n=80,
            token_min_n=60,
            merge_len=20,
            cross_fade_ms=50.0,
        )
        t_gen1 = time.perf_counter()
        total_gen = t_gen1 - t_gen0
        audio_secs = gen_audio.shape[-1] / gen_sr
        rtf = total_gen / audio_secs if audio_secs > 0 else 0.0
        first_chunk = (self.tts.sent_times[0]["t_end"] - t_gen0
                       if self.tts.sent_times else total_gen)
        metrics = {
            "ref_s": t_ref,
            "n_sent": len(self.tts.sent_times),
            "first_chunk_s": first_chunk,        # 首帧时延
            "total_gen_s": total_gen,
            "audio_s": audio_secs,
            "rtf": rtf,
            "sent": self.tts.sent_times,
        }
        return gen_audio, gen_sr, metrics


# --------------------------------------------------------------------------- #
# 5) 任务调度
# --------------------------------------------------------------------------- #
def worker(gpu_id, task_slice, log_dir, vad_pref="funasr"):
    # 逻辑 gpu_id -> 物理 GPU（跳过被占用的 0/1）
    phys = PHYSICAL_GPUS[gpu_id % len(PHYSICAL_GPUS)]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(phys)
    ensure_vad_backend(vad_pref)          # 幂等，主进程已预下载/验证
    cloner = VoiceCloner(phys)
    done = 0
    for lang, ref_id, ref_path, t_idx, text in task_slice:
        out_wav = make_out_path(lang, ref_id, t_idx, text)
        try:
            audio, sr, m = cloner.clone(lang, ref_path, text)
            save_wav(out_wav, audio, sr)
            done += 1
            logger.info(
                f"[GPU{phys}] {ref_id}__text{t_idx:02d} OK ({done}/{len(task_slice)}) "
                f"n_sent={m['n_sent']} first_chunk={m['first_chunk_s']:.2f}s "
                f"gen={m['total_gen_s']:.2f}s audio={m['audio_s']:.2f}s "
                f"rtf={m['rtf']:.2f} ref={m['ref_s']:.2f}s -> {out_wav}")
            logger.info(
                f"[GPU{phys}]   sentences: "
                + ", ".join(f"[s{i+1} gen={d['gen_secs']:.2f}s "
                            f"aud={d['audio_secs']:.2f}s rtf={d['rtf']:.2f}]"
                            for i, d in enumerate(m["sent"])))
            with open(os.path.join(OUTPUT_ROOT, "metrics.tsv"), "a") as f:
                f.write(f"{lang}\t{ref_id}\t{t_idx}\t{text_preview(text)}\t"
                        f"{m['first_chunk_s']:.3f}\t{m['total_gen_s']:.3f}\t"
                        f"{m['audio_s']:.3f}\t{m['rtf']:.3f}\t{m['n_sent']}\n")
        except Exception as e:
            logger.error(f"[GPU{phys}] {ref_id}__text{t_idx:02d} FAILED: {e}")
            with open(os.path.join(log_dir, f"fail_gpu{gpu_id}.log"), "a") as f:
                f.write(f"{ref_id}\t{t_idx}\t{text}\t{e}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true", help="只跑 1 CN×2 + 1 EN×1 验证")
    ap.add_argument("--num_gpus", type=int, default=len(PHYSICAL_GPUS))
    ap.add_argument("--only", default=None, help="仅跑特定 ref_id 前缀，如 CN_1_30s")
    ap.add_argument("--vad", choices=["funasr", "energy"], default="funasr",
                    help="VAD 后端：funasr(fsmn-vad,默认) 或 energy(纯torch)")
    ap.add_argument("--dryrun", action="store_true",
                    help="只打印每个音色分到的文本片段，不推理")
    args = ap.parse_args()

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    if args.dryrun:
        cn = load_texts(TEXT_CN, TEXTS_PER_LANG)
        en = load_texts(TEXT_EN, TEXTS_PER_LANG)
        for i in range(len(REF_CN)):
            s = cn[i * TXT_PER_SPK:(i + 1) * TXT_PER_SPK]
            print(f"CN_{i+1}_30s <- lines {i*TXT_PER_SPK+1}-{(i+1)*TXT_PER_SPK}: "
                  + " | ".join(t[:18] for t in s))
        for i in range(len(REF_EN)):
            s = en[i * TXT_PER_SPK:(i + 1) * TXT_PER_SPK]
            print(f"EN_{i+1}_30s <- lines {i*TXT_PER_SPK+1}-{(i+1)*TXT_PER_SPK}: "
                  + " | ".join(t[:18] for t in s))
        return

    tasks = build_tasks()

    if args.sanity:
        tasks = [t for t in build_tasks()
                 if (t[0] == "cn" and t[1] == "CN_1_30s" and t[3] <= 2)
                 or (t[0] == "en" and t[1] == "EN_1_30s" and t[3] <= 1)]
    if args.only:
        tasks = [t for t in tasks if args.only in t[1]]

    logger.info(f"Total tasks: {len(tasks)}")
    log_dir = os.path.join(CUR_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)

    # metrics.tsv 表头（全量跑一次即可；并发追加按行原子写）
    metrics_path = os.path.join(OUTPUT_ROOT, "metrics.tsv")
    if not os.path.exists(metrics_path):
        with open(metrics_path, "w") as f:
            f.write("lang\tref_id\ttext_idx\ttext\tfirst_chunk_s\ttotal_gen_s\taudio_s\trtf\tn_sent\n")

    # 主进程先初始化/验证 VAD（提前下载模型，避免 worker 并发抢）
    ensure_vad_backend(args.vad)

    if args.sanity or len(tasks) <= 8:
        # 单进程顺序执行（用第一块空闲物理卡，默认 GPU 2）
        phys = PHYSICAL_GPUS[0]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(phys)
        ensure_vad_backend(args.vad)
        cloner = VoiceCloner(phys)
        for lang, ref_id, ref_path, t_idx, text in tasks:
            out_wav = make_out_path(lang, ref_id, t_idx, text)
            try:
                audio, sr, m = cloner.clone(lang, ref_path, text)
                save_wav(out_wav, audio, sr)
                logger.info(
                    f"{ref_id}__text{t_idx:02d} OK "
                    f"n_sent={m['n_sent']} first_chunk={m['first_chunk_s']:.2f}s "
                    f"gen={m['total_gen_s']:.2f}s audio={m['audio_s']:.2f}s "
                    f"rtf={m['rtf']:.2f} ref={m['ref_s']:.2f}s -> {out_wav}")
                logger.info(
                    f"  sentences: "
                    + ", ".join(f"[s{i+1} gen={d['gen_secs']:.2f}s "
                                f"aud={d['audio_secs']:.2f}s rtf={d['rtf']:.2f}]"
                                for i, d in enumerate(m["sent"])))
                with open(metrics_path, "a") as f:
                    f.write(f"{lang}\t{ref_id}\t{t_idx}\t{text_preview(text)}\t"
                            f"{m['first_chunk_s']:.3f}\t{m['total_gen_s']:.3f}\t"
                            f"{m['audio_s']:.3f}\t{m['rtf']:.3f}\t{m['n_sent']}\n")
            except Exception as e:
                logger.error(f"{ref_id}__text{t_idx:02d} FAILED: {e}")
                with open(os.path.join(log_dir, "fail.log"), "a") as f:
                    f.write(f"{ref_id}\t{t_idx}\t{text}\t{e}\n")
        return

    # 多 GPU 并行（仅使用 PHYSICAL_GPUS，跳过被占用的 0/1）
    num_gpus = min(args.num_gpus, len(PHYSICAL_GPUS))
    ctx = multiprocessing.get_context("spawn")
    procs = []
    for gpu_id in range(num_gpus):
        slice_ = [t for idx, t in enumerate(tasks) if idx % num_gpus == gpu_id]
        p = ctx.Process(target=worker, args=(gpu_id, slice_, log_dir, args.vad))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
