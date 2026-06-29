import os
import inspect
from pathlib import Path
from typing import Optional, Tuple
from safetensors.torch import load_file
from f5_tts.infer.utils_infer import load_vocoder, infer_process
from f5_tts.model import CFM, DiT
from config import (
    F5_MODEL_DIR, VOCOS_LOCAL_DIR, DEVICE,
    MODEL_CONFIG, CFM_CONFIG, INFERENCE_CONFIG
)


class ModelLoader:
    def __init__(self, vocab_char_map):
        self.model_instance = None
        self.vocoder_instance = None
        self.vocab_char_map = vocab_char_map
        self.is_loaded = False

    def load_model(self, progress_callback=None) -> bool:
        try:
            if progress_callback:
                progress_callback("📥 加载模型中...")

            CKPT_PATH = str(F5_MODEL_DIR / "model_1250000.safetensors")
            VOCOS_LOCAL_PATH = str(VOCOS_LOCAL_DIR)

            if not os.path.exists(CKPT_PATH):
                raise FileNotFoundError(f"模型不存在：{CKPT_PATH}\n请确保模型文件已下载到:\n{CKPT_PATH}")

            if self.vocab_char_map is None:
                raise RuntimeError("无法加载词汇表 (vocab.txt)。合成将产生乱码。")

            dit_sig = inspect.signature(DiT.__init__)
            INPUT_VOCAB_SIZE = len(self.vocab_char_map) + 1

            dit_kwargs = MODEL_CONFIG.copy()

            if 'text_num_embeds' in list(dit_sig.parameters.keys()):
                dit_kwargs['text_num_embeds'] = INPUT_VOCAB_SIZE
                print(f"📝 设置文本嵌入维度：{INPUT_VOCAB_SIZE}")

            transformer = DiT(**dit_kwargs)

            cfm_kwargs = CFM_CONFIG.copy()
            cfm_kwargs['transformer'] = transformer
            cfm_kwargs['vocab_char_map'] = self.vocab_char_map

            self.model_instance = CFM(**cfm_kwargs)

            checkpoint = load_file(CKPT_PATH, device=DEVICE)
            cleaned_checkpoint = {k.replace("ema_model.", ""): v for k, v in checkpoint.items()}

            self.model_instance.load_state_dict(cleaned_checkpoint, strict=False)
            self.model_instance = self.model_instance.to(DEVICE).eval()

            self.vocoder_instance = load_vocoder(
                vocoder_name="vocos",
                is_local=True,
                local_path=str(VOCOS_LOCAL_DIR),
                device=DEVICE
            )

            self.is_loaded = True
            if progress_callback:
                progress_callback("✅ 模型加载成功！")
            return True

        except Exception as e:
            if progress_callback:
                progress_callback(f"❌ 模型加载失败：{e}")
            return False

    def infer(self, ref_audio: str, ref_text: str, gen_text: str) -> Tuple:
        if not self.is_loaded:
            raise RuntimeError("模型未加载，请先加载模型")

        kwargs = {
            'ref_audio': ref_audio,
            'ref_text': ref_text,
            'gen_text': gen_text,
            'model_obj': self.model_instance,
            'vocoder': self.vocoder_instance,
            'device': DEVICE,
            **INFERENCE_CONFIG
        }

        result = infer_process(**kwargs)

        if isinstance(result, tuple) and len(result) >= 2:
            wav = result[0]
            sr_out = result[1]
        else:
            wav = result
            sr_out = 24000

        if hasattr(wav, 'cpu'):
            wav = wav.cpu().numpy()
        if wav.ndim > 1:
            wav = wav.squeeze()

        return wav, sr_out

    def is_model_loaded(self) -> bool:
        return self.is_loaded
