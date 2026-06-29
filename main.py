import os
import sys
from pathlib import Path
import tkinter as tk
from gui import F5TTSGui
from config import MODEL_CACHE_DIR, VOCOS_LOCAL_DIR, USER_DATA_DIR, GENERATED_AUDIO_DIR

os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
os.makedirs(VOCOS_LOCAL_DIR, exist_ok=True)
os.makedirs(USER_DATA_DIR, exist_ok=True)
os.makedirs(GENERATED_AUDIO_DIR, exist_ok=True)

os.environ['HF_HOME'] = str(MODEL_CACHE_DIR)
os.environ['XDG_CACHE_HOME'] = str(MODEL_CACHE_DIR)

try:
    from f5_tts.infer.utils_infer import load_vocoder, infer_process
    from f5_tts.model import CFM, DiT
    from safetensors.torch import load_file
except ImportError as e:
    print(f"❌ 依赖缺失：{e}")
    print("💡 请运行: pip install -U f5-tts")
    sys.exit(1)


if __name__ == "__main__":
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except:
        pass

    root = tk.Tk()
    app = F5TTSGui(root)
    
    app.logger.info("正在自动加载模型...")
    app.load_model_bg()
    
    root.mainloop()
