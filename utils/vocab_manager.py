from pathlib import Path
from importlib.resources import files
from typing import Optional, Dict
from config import BASE_DIR, MODEL_CACHE_DIR


class VocabManager:
    def __init__(self):
        self.vocab_char_map: Optional[Dict[str, int]] = None
        self.load_vocab()

    def load_vocab(self) -> Optional[Dict[str, int]]:
        try:
            vocab_path = files("f5_tts.infer.examples").joinpath("vocab.txt")
            with open(vocab_path, 'r', encoding='utf-8') as f:
                vocab_lines = f.readlines()

            char_map = {}
            for idx, line in enumerate(vocab_lines):
                char = line.strip()
                if char:
                    char_map[char] = idx

            if not char_map:
                raise ValueError("vocab.txt 为空")

            print(f"✅ 成功加载词汇表，共 {len(char_map)} 个字符")
            self.vocab_char_map = char_map
            return char_map
        except Exception as e:
            print(f"⚠️ 加载 vocab.txt 失败：{e}")
            print("⚠️ 尝试寻找本地备用文件...")
            return self._load_local_vocab()

    def _load_local_vocab(self) -> Optional[Dict[str, int]]:
        local_paths = [
            BASE_DIR / "vocab.txt",
            MODEL_CACHE_DIR / "vocab.txt",
            Path(__file__).parent.parent / "vocab.txt"
        ]
        for p in local_paths:
            if p.exists():
                try:
                    with open(p, 'r', encoding='utf-8') as f:
                        lines = f.readlines()
                    char_map = {line.strip(): idx for idx, line in enumerate(lines) if line.strip()}
                    if char_map:
                        print(f"✅ 从本地文件加载词汇表成功：{p}")
                        self.vocab_char_map = char_map
                        return char_map
                except:
                    continue

        print("❌ 严重错误：无法找到 vocab.txt。合成将失败或产生乱码。")
        print("💡 解决方法：请从 F5-TTS 仓库下载 src/f5_tts/infer/examples/vocab.txt 并放入项目根目录。")
        return None

    def get_vocab_size(self) -> int:
        return len(self.vocab_char_map) + 1 if self.vocab_char_map else 0

    def is_loaded(self) -> bool:
        return self.vocab_char_map is not None
