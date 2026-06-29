import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Tuple
from config import AUDIO_PREPROCESS_CONFIG, TARGET_SR


class AudioProcessor:
    def __init__(self):
        self.config = AUDIO_PREPROCESS_CONFIG

    def preprocess_audio(self, input_path: Path, output_path: Path, target_sr: int = TARGET_SR) -> Tuple[bool, float]:
        try:
            y, sr = librosa.load(str(input_path), sr=None)
            
            yt, index = librosa.effects.trim(y, top_db=self.config["trim_top_db"])
            
            if len(yt) < sr * self.config["min_duration"]:
                yt = y
            
            if sr != target_sr:
                y_resampled = librosa.resample(yt, orig_sr=sr, target_sr=target_sr)
            else:
                y_resampled = yt
            
            max_val = np.max(np.abs(y_resampled))
            if max_val > 0:
                y_resampled = y_resampled / max_val * self.config["normalize_factor"]
            
            sf.write(str(output_path), y_resampled, target_sr)
            duration = len(y_resampled) / target_sr
            return True, duration
        except Exception as e:
            return False, str(e)

    def save_raw_audio(self, audio_data: np.ndarray, output_path: Path, sr: int = TARGET_SR):
        sf.write(str(output_path), audio_data, sr)

    def load_audio(self, audio_path: Path):
        return sf.read(str(audio_path))
