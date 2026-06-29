from pathlib import Path
import torch

BASE_DIR = Path(__file__).parent.resolve()

MODEL_CACHE_DIR = BASE_DIR / "F5-TTS_Emilia-ZH-EN"
F5_MODEL_DIR = MODEL_CACHE_DIR
VOCOS_LOCAL_DIR = MODEL_CACHE_DIR / "vocos-mel-24khz"

TARGET_SR = 24000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_CONFIG = {
    "dim": 1024,
    "depth": 22,
    "heads": 16,
    "ff_mult": 2,
    "text_dim": 512,
    "conv_layers": 4
}

CFM_CONFIG = {
    "num_channels": 100,
    "sigma": 0.0,
    "odeint_kwargs": {"method": "euler"},
    "audio_drop_prob": 0.3,
    "cond_drop_prob": 0.2
}

INFERENCE_CONFIG = {
    "speed": 1.0,
    "cfg_strength": 1.0,
    "sway_sampling_coef": 0.0,
    "nfe_step": 50
}

AUDIO_PREPROCESS_CONFIG = {
    "trim_top_db": 25,
    "min_duration": 0.5,
    "normalize_factor": 0.8
}

USER_DATA_DIR = BASE_DIR / "user_data"
USERS_DIR = USER_DATA_DIR / "users"
USER_INFO_FILE = USER_DATA_DIR / "users.json"

GENERATED_AUDIO_DIR = BASE_DIR / "generated_audio"

REFERENCE_TEXTS = [
    "今天天气真好阳光明媚适合出门散步",
    "人工智能技术发展带来生活便利",
    "我喜欢阅读历史和科学书籍",
    "音乐能跨越文化障碍连接心灵",
    "保持健康生活方式很重要"
]
