"""从 ModelScope 下载 FireRedTTS3 模型到 pretrained_models/"""
import os
from modelscope.hub.snapshot_download import snapshot_download

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pretrained_models')
os.makedirs(OUT, exist_ok=True)
snapshot_download('FireRedTeam/FireRedTTS3', local_dir=OUT)
print('MODEL_DOWNLOAD_DONE')
