import os
import sys
import time
import json
import shutil
import inspect
import threading
import tempfile
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from datetime import datetime

os.environ["TORCHAUDIO_USE_BACKEND_DISPATCHER"] = "0"
os.environ["TORCHAUDIO_BACKEND"] = "soundfile"

import numpy as np
import sounddevice as sd
import soundfile as sf
import librosa
import torch
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
from importlib.resources import files
from safetensors.torch import load_file

try:
    from f5_tts.infer.utils_infer import load_vocoder, infer_process
    from f5_tts.model import CFM, DiT
except ImportError as e:
    print(f"❌ 依赖缺失：{e}")
    print("💡 请运行: pip install -U f5-tts")
    sys.exit(1)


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


class Logger:
    def __init__(self, log_widget: Optional[scrolledtext.ScrolledText] = None):
        self.log_widget = log_widget

    def set_log_widget(self, log_widget: scrolledtext.ScrolledText):
        self.log_widget = log_widget

    def log(self, msg: str, level: str = "INFO"):
        timestamp = time.strftime('%H:%M:%S')
        formatted_msg = f"[{timestamp}]{msg}\n"

        print(formatted_msg, end='')

        if self.log_widget:
            self.log_widget.config(state="normal")
            self.log_widget.insert("end", formatted_msg)
            self.log_widget.see("end")
            self.log_widget.config(state="disabled")

    def info(self, msg: str):
        self.log(f"ℹ️{msg}")

    def success(self, msg: str):
        self.log(f"✅{msg}")

    def warning(self, msg: str):
        self.log(f"⚠️{msg}")

    def error(self, msg: str):
        self.log(f"❌{msg}")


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


class UserManager:
    def __init__(self):
        self.users: Dict[str, dict] = {}
        self._ensure_directories()
        self._load_users()

    def _ensure_directories(self):
        USERS_DIR.mkdir(parents=True, exist_ok=True)
        USER_INFO_FILE.parent.mkdir(parents=True, exist_ok=True)

    def _load_users(self):
        if USER_INFO_FILE.exists():
            try:
                with open(USER_INFO_FILE, 'r', encoding='utf-8') as f:
                    self.users = json.load(f)
            except Exception as e:
                print(f"加载用户数据失败: {e}")
                self.users = {}
        else:
            self.users = {}

    def _save_users(self):
        try:
            with open(USER_INFO_FILE, 'w', encoding='utf-8') as f:
                json.dump(self.users, f, ensure_ascii=False, indent=2)
        except Exception as e:
            raise Exception(f"保存用户数据失败: {e}")

    def add_user(self, name: str, audio_file: str, reference_text: str) -> bool:
        if not name or not name.strip():
            raise ValueError("用户名不能为空")

        name = name.strip()
        user_id = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        if user_id in self.users:
            raise ValueError("用户已存在")

        user_dir = USERS_DIR / user_id
        user_dir.mkdir(parents=True, exist_ok=True)

        audio_filename = f"{user_id}.wav"
        audio_path = user_dir / audio_filename

        try:
            shutil.copy2(audio_file, str(audio_path))
        except Exception as e:
            raise Exception(f"复制音频文件失败: {e}")

        self.users[user_id] = {
            "name": name,
            "user_id": user_id,
            "audio_file": str(audio_path),
            "reference_text": reference_text,
            "created_at": datetime.now().isoformat()
        }

        self._save_users()
        return True

    def get_user(self, user_id: str) -> Optional[dict]:
        return self.users.get(user_id)

    def get_all_users(self) -> List[dict]:
        return list(self.users.values())

    def get_user_names(self) -> List[str]:
        return [user['name'] for user in self.users.values()]

    def get_user_ids(self) -> List[str]:
        return list(self.users.keys())

    def delete_user(self, user_id: str) -> bool:
        if user_id not in self.users:
            return False

        user = self.users[user_id]
        user_dir = Path(user['audio_file']).parent

        try:
            if user_dir.exists():
                shutil.rmtree(user_dir)
        except Exception as e:
            print(f"删除用户目录失败: {e}")

        del self.users[user_id]
        self._save_users()
        return True

    def update_user_audio(self, user_id: str, new_audio_file: str, new_reference_text: str) -> bool:
        if user_id not in self.users:
            return False

        user = self.users[user_id]
        user_dir = Path(user['audio_file']).parent

        audio_filename = f"{user_id}.wav"
        new_audio_path = user_dir / audio_filename

        try:
            shutil.copy2(new_audio_file, str(new_audio_path))
        except Exception as e:
            raise Exception(f"复制音频文件失败: {e}")

        user['audio_file'] = str(new_audio_path)
        user['reference_text'] = new_reference_text
        user['updated_at'] = datetime.now().isoformat()

        self._save_users()
        return True

    def get_user_count(self) -> int:
        return len(self.users)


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

        audio_data, sr = librosa.load(ref_audio, sr=24000, mono=True)
        
        temp_audio_file = None
        try:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
                temp_audio_file = f.name
                sf.write(temp_audio_file, audio_data, 24000)
            
            kwargs = {
                'ref_audio': temp_audio_file,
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
        finally:
            if temp_audio_file and os.path.exists(temp_audio_file):
                try:
                    os.unlink(temp_audio_file)
                except:
                    pass

    def is_model_loaded(self) -> bool:
        return self.is_loaded


class UserRegistrationWindow:
    def __init__(self, parent, user_manager, on_success_callback):
        self.parent = parent
        self.user_manager = user_manager
        self.on_success_callback = on_success_callback

        self.audio_processor = AudioProcessor()
        self.logger = Logger()

        self.is_recording = False
        self.recording_data = []
        self.current_audio_file = None
        self.selected_ref_text = ""

        self.window = tk.Toplevel(parent)
        self.window.title("注册新用户")
        self.window.geometry("700x750")
        self.window.resizable(False, False)

        self.window.transient(parent)
        self.window.grab_set()

        self.create_ui()

    def create_ui(self):
        main_frame = ttk.Frame(self.window, padding=20)
        main_frame.pack(fill="both", expand=True)

        title_label = ttk.Label(main_frame, text="新用户注册", font=("微软雅黑", 16, "bold"))
        title_label.pack(pady=(0, 20))

        name_frame = ttk.LabelFrame(main_frame, text="用户信息", padding=10)
        name_frame.pack(fill="x", pady=(0, 15))

        ttk.Label(name_frame, text="用户姓名：", font=("微软雅黑", 10)).pack(anchor="w")
        self.entry_name = ttk.Entry(name_frame, font=("微软雅黑", 11))
        self.entry_name.pack(fill="x", pady=(5, 0))
        self.entry_name.bind("<KeyRelease>", self.validate_name)

        self.lbl_name_status = ttk.Label(name_frame, text="", font=("微软雅黑", 9))
        self.lbl_name_status.pack(anchor="w", pady=(5, 0))

        ref_text_frame = ttk.LabelFrame(main_frame, text="参考文本", padding=10)
        ref_text_frame.pack(fill="both", expand=True, pady=(0, 15))

        ttk.Label(ref_text_frame, text="请选择一段参考文本并朗读：", font=("微软雅黑", 10)).pack(anchor="w")

        ref_text_container = ttk.Frame(ref_text_frame)
        ref_text_container.pack(fill="both", expand=True, pady=(5, 0))

        self.ref_text_listbox = tk.Listbox(ref_text_container, height=5, font=("微软雅黑", 10))
        scrollbar = ttk.Scrollbar(ref_text_container, orient="vertical", command=self.ref_text_listbox.yview)
        self.ref_text_listbox.configure(yscrollcommand=scrollbar.set)

        self.ref_text_listbox.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        for i, text in enumerate(REFERENCE_TEXTS):
            self.ref_text_listbox.insert(tk.END, f"{i+1}. {text}")

        self.ref_text_listbox.bind("<<ListboxSelect>>", self.on_ref_text_select)

        self.lbl_selected_text = ttk.Label(ref_text_frame, text="", font=("微软雅黑", 9, "italic"), 
                                           foreground="#666", wraplength=650)
        self.lbl_selected_text.pack(anchor="w", pady=(10, 0))

        record_frame = ttk.LabelFrame(main_frame, text="语音录制", padding=10)
        record_frame.pack(fill="x", pady=(0, 15))

        record_btn_frame = ttk.Frame(record_frame)
        record_btn_frame.pack(fill="x")

        self.btn_record = ttk.Button(record_btn_frame, text="🎤 开始录音", command=self.toggle_record)
        self.btn_record.pack(side="left", padx=5)

        self.btn_play = ttk.Button(record_btn_frame, text="▶️ 播放录音", command=self.play_recording, state="disabled")
        self.btn_play.pack(side="left", padx=5)

        self.lbl_record_status = ttk.Label(record_frame, text="状态：未开始录音", foreground="gray")
        self.lbl_record_status.pack(pady=(10, 0))

        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill="x", pady=(10, 0))

        self.btn_submit = ttk.Button(button_frame, text="✅ 提交注册", command=self.submit_registration, state="disabled")
        self.btn_submit.pack(side="right", padx=3)

        self.btn_cancel = ttk.Button(button_frame, text="❌ 取消", command=self.close_window)
        self.btn_cancel.pack(side="right", padx=3)

        self.window.protocol("WM_DELETE_WINDOW", self.close_window)

    def validate_name(self, event=None):
        name = self.entry_name.get().strip()
        if not name:
            self.lbl_name_status.config(text="请输入用户姓名", foreground="red")
            self.check_ready()
            return False
        elif len(name) < 2:
            self.lbl_name_status.config(text="用户姓名至少需要2个字符", foreground="orange")
            self.check_ready()
            return False
        elif len(name) > 20:
            self.lbl_name_status.config(text="用户姓名不能超过20个字符", foreground="orange")
            self.check_ready()
            return False
        else:
            self.lbl_name_status.config(text="✓ 姓名格式正确", foreground="green")
            self.check_ready()
            return True

    def on_ref_text_select(self, event):
        selection = self.ref_text_listbox.curselection()
        if selection:
            index = selection[0]
            self.selected_ref_text = REFERENCE_TEXTS[index]
            self.lbl_selected_text.config(text=f"已选择：{self.selected_ref_text}")
            self.check_ready()
        else:
            self.selected_ref_text = ""
            self.lbl_selected_text.config(text="")
            self.check_ready()

    def toggle_record(self):
        if not self.is_recording:
            self.is_recording = True
            self.recording_data = []
            self.btn_record.config(text="⏹️ 停止录音")
            self.lbl_record_status.config(text="状态：🔴 录音中...", foreground="red")
            self.logger.info("开始录音...")

            def callback(indata, frames, time, status):
                if status: self.logger.warning(f"音频状态：{status}")
                self.recording_data.append(indata.copy())

            try:
                self.stream = sd.InputStream(samplerate=TARGET_SR, channels=1, callback=callback)
                self.stream.start()
            except Exception as e:
                self.logger.error(f"录音失败：{e}")
                self.is_recording = False
                self.btn_record.config(text="🎤 开始录音")
                self.lbl_record_status.config(text="状态：录音失败", foreground="red")
        else:
            self.is_recording = False
            if hasattr(self, 'stream'):
                self.stream.stop()
                self.stream.close()

            self.btn_record.config(text="🎤 重新录音")
            self.lbl_record_status.config(text="状态：⏳ 处理音频...", foreground="blue")

            if len(self.recording_data) > 0:
                audio_data = np.concatenate(self.recording_data, axis=0)
                threading.Thread(target=self.process_recorded_audio, args=(audio_data,), daemon=True).start()
            else:
                self.logger.warning("未检测到声音")
                self.lbl_record_status.config(text="状态：未录音", foreground="gray")
                self.btn_record.config(text="🎤 开始录音")

    def process_recorded_audio(self, audio_data):
        try:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_path = Path(temp_file.name)
                self.audio_processor.save_raw_audio(audio_data, temp_path)
                
                success, info = self.audio_processor.preprocess_audio(temp_path, temp_path)
            
            if success:
                duration = info
                self.current_audio_file = temp_path
                
                self.window.after(0, lambda: self.lbl_record_status.config(
                    text=f"状态：✅ 录音处理完成 (时长: {duration:.2f}s)", foreground="green"))
                self.window.after(0, lambda: self.btn_play.config(state="normal"))
                self.window.after(0, lambda: self.check_ready())
                
                self.logger.success(f"录音处理完成！时长：{duration:.2f}s")
            else:
                self.window.after(0, lambda: self.lbl_record_status.config(
                    text=f"状态：❌ 音频处理失败 - {info}", foreground="red"))
                self.logger.error(f"音频处理失败：{info}")
        except Exception as e:
            self.window.after(0, lambda: self.lbl_record_status.config(
                text=f"状态：❌ 处理异常 - {str(e)}", foreground="red"))
            self.logger.error(f"音频处理异常：{e}")

    def play_recording(self):
        if self.current_audio_file and os.path.exists(self.current_audio_file):
            data, fs = self.audio_processor.load_audio(self.current_audio_file)
            sd.play(data, fs)
            self.logger.info("播放录音")

    def check_ready(self):
        name = self.entry_name.get().strip()
        name_valid = len(name) >= 2 and len(name) <= 20
        has_ref_text = len(self.selected_ref_text) > 0
        has_audio = self.current_audio_file is not None

        if name_valid and has_ref_text and has_audio:
            self.btn_submit.config(state="normal")
        else:
            self.btn_submit.config(state="disabled")

    def submit_registration(self):
        name = self.entry_name.get().strip()
        
        if not name:
            messagebox.showerror("错误", "请输入用户姓名")
            return
        
        if not self.selected_ref_text:
            messagebox.showerror("错误", "请选择参考文本")
            return
        
        if not self.current_audio_file:
            messagebox.showerror("错误", "请先录制语音")
            return

        try:
            self.user_manager.add_user(name, str(self.current_audio_file), self.selected_ref_text)
            messagebox.showinfo("成功", f"用户 '{name}' 注册成功！")
            self.on_success_callback()
            self.close_window()
        except Exception as e:
            messagebox.showerror("错误", f"注册失败：{str(e)}")

    def close_window(self):
        if self.is_recording:
            if hasattr(self, 'stream'):
                try:
                    self.stream.stop()
                    self.stream.close()
                except:
                    pass
        
        self.window.destroy()


class UserManagementWindow:
    def __init__(self, parent, user_manager, on_change_callback):
        self.parent = parent
        self.user_manager = user_manager
        self.on_change_callback = on_change_callback

        self.window = tk.Toplevel(parent)
        self.window.title("用户管理")
        self.window.geometry("550x500")
        self.window.resizable(False, False)

        self.window.transient(parent)
        self.window.grab_set()

        self.create_ui()
        self.load_users()

    def create_ui(self):
        main_frame = ttk.Frame(self.window, padding=20)
        main_frame.pack(fill="both", expand=True)

        title_label = ttk.Label(main_frame, text="用户管理", font=("微软雅黑", 16, "bold"))
        title_label.pack(pady=(0, 20))

        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill="x", pady=(0, 15))

        self.btn_register = ttk.Button(button_frame, text="➕ 注册新用户", command=self.open_registration_window)
        self.btn_register.pack(side="left", padx=3)

        self.btn_delete = ttk.Button(button_frame, text="🗑️ 删除用户", command=self.delete_user, state="disabled")
        self.btn_delete.pack(side="left", padx=3)

        user_list_frame = ttk.LabelFrame(main_frame, text="用户列表", padding=10)
        user_list_frame.pack(fill="both", expand=True, pady=(0, 15))

        columns = ("name", "created_at")
        self.user_tree = ttk.Treeview(user_list_frame, columns=columns, show="headings", selectmode="browse")
        
        self.user_tree.heading("name", text="用户姓名")
        self.user_tree.heading("created_at", text="注册时间")
        
        self.user_tree.column("name", width=250)
        self.user_tree.column("created_at", width=280)
        
        self.user_tree.pack(fill="both", expand=True)
        
        scrollbar = ttk.Scrollbar(user_list_frame, orient="vertical", command=self.user_tree.yview)
        self.user_tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")

        self.user_tree.bind("<<TreeviewSelect>>", self.on_user_select)

        close_button_frame = ttk.Frame(main_frame)
        close_button_frame.pack(fill="x")

        ttk.Button(close_button_frame, text="关闭", command=self.close_window).pack(side="right", padx=3)

        self.window.protocol("WM_DELETE_WINDOW", self.close_window)

    def load_users(self):
        for item in self.user_tree.get_children():
            self.user_tree.delete(item)

        users = self.user_manager.get_all_users()
        for user in users:
            created_time = user.get('created_at', 'N/A')[:19] if user.get('created_at') else 'N/A'
            self.user_tree.insert("", "end", values=(
                user['name'],
                created_time
            ))

        user_count = len(users)
        self.btn_delete.config(state="disabled" if user_count == 0 else "normal")

    def on_user_select(self, event):
        selection = self.user_tree.selection()
        if selection:
            self.btn_delete.config(state="normal")
        else:
            self.btn_delete.config(state="disabled")

    def open_registration_window(self):
        registration_window = UserRegistrationWindow(
            self.window,
            self.user_manager,
            self.on_user_registered
        )

    def on_user_registered(self):
        self.load_users()
        self.on_change_callback()

    def delete_user(self):
        selection = self.user_tree.selection()
        if not selection:
            messagebox.showwarning("提示", "请先选择要删除的用户")
            return

        item = selection[0]
        values = self.user_tree.item(item, "values")
        user_name = values[0]
        
        users = self.user_manager.get_all_users()
        user = next((u for u in users if u['name'] == user_name), None)
        
        if not user:
            messagebox.showerror("错误", "未找到用户信息")
            return
        
        user_id = user['user_id']

        confirm = messagebox.askyesno(
            "确认删除",
            f"确定要删除用户 '{user_name}' 吗？\n\n此操作将删除该用户的所有数据，无法恢复！",
            icon="warning"
        )

        if confirm:
            try:
                success = self.user_manager.delete_user(user_id)
                if success:
                    messagebox.showinfo("成功", f"用户 '{user_name}' 已删除")
                    self.load_users()
                    self.on_change_callback()
                else:
                    messagebox.showerror("错误", "删除用户失败")
            except Exception as e:
                messagebox.showerror("错误", f"删除用户时出错：{str(e)}")

    def close_window(self):
        self.window.destroy()


class F5TTSGui:
    def __init__(self, root):
        self.root = root
        self.root.title("F5-TTS 音色克隆 ")
        self.root.geometry("900x850")

        self.ref_audio_file = None
        self.result_audio_data = None
        self.result_sr = None
        self.ref_text_content = ""
        self.selected_user_id = None

        self.is_recording = False
        self.recording_data = []

        self.audio_processor = AudioProcessor()
        self.vocab_manager = VocabManager()
        self.model_loader = ModelLoader(self.vocab_manager.vocab_char_map)
        self.logger = Logger()
        self.user_manager = UserManager()

        self.create_ui()
        self.logger.set_log_widget(self.log_text)

        self.logger.info(f"初始化完成 | 设备：{DEVICE.upper()}")
        self.logger.info("支持：🎤 录音 / 📂 本地WAV文件")

        if self.vocab_manager.is_loaded():
            self.logger.success(f"词汇表已加载：{self.vocab_manager.get_vocab_size()} 字符 (合成正常)")
        else:
            self.logger.warning("词汇表未加载！合成结果可能是乱码。请检查 vocab.txt")

        self.load_users()

    def create_ui(self):
        user_frame = ttk.LabelFrame(self.root, text="用户管理", padding=10)
        user_frame.pack(fill="x", padx=10, pady=5)

        user_btn_frame = ttk.Frame(user_frame)
        user_btn_frame.pack(fill="x")

        self.btn_manage_users = ttk.Button(user_btn_frame, text="👥 用户管理", command=self.open_user_management_window)
        self.btn_manage_users.pack(side="left", padx=3)

        self.lbl_user_count = ttk.Label(user_btn_frame, text=f"已注册用户：{self.user_manager.get_user_count()} 人")
        self.lbl_user_count.pack(side="left", padx=15)

        user_select_frame = ttk.Frame(user_frame)
        user_select_frame.pack(fill="x", padx=10, pady=(10, 0))

        ttk.Label(user_select_frame, text="选择用户：", font=("微软雅黑", 10)).pack(side="left")

        self.user_combobox = ttk.Combobox(user_select_frame, font=("微软雅黑", 10), state="readonly")
        self.user_combobox.pack(side="left", padx=3, fill="x", expand=True)
        self.user_combobox.bind("<<ComboboxSelected>>", self.on_user_select)

        self.lbl_selected_user = ttk.Label(user_select_frame, text="未选择用户", foreground="gray")
        self.lbl_selected_user.pack(side="left", padx=8)

        text_frame = ttk.LabelFrame(self.root, text="输入要合成的文本", padding=10)
        text_frame.pack(fill="both", expand=True, padx=10, pady=5)
        self.text_input = scrolledtext.ScrolledText(text_frame, height=6, font=("微软雅黑", 11))
        self.text_input.pack(fill="both", expand=True)
        self.text_input.insert("1.0", "请输入你想让AI说的话...")

        synth_frame = ttk.LabelFrame(self.root, text="合成", padding=10)
        synth_frame.pack(fill="x", padx=10, pady=5)
        s_btn_frame = ttk.Frame(synth_frame)
        s_btn_frame.pack()

        self.btn_synth = ttk.Button(s_btn_frame, text="🚀 开始音色克隆", command=self.start_synth, state="disabled")
        self.btn_synth.pack(side="left", padx=3)

        self.btn_play_res = ttk.Button(s_btn_frame, text="▶️ 播放结果", command=self.play_res, state="disabled")
        self.btn_play_res.pack(side="left", padx=3)
        self.btn_save_res = ttk.Button(s_btn_frame, text="💾 保存结果", command=self.save_res, state="disabled")
        self.btn_save_res.pack(side="left", padx=3)

        log_frame = ttk.LabelFrame(self.root, text="运行日志", padding=5)
        log_frame.pack(fill="both", expand=True, padx=10, pady=5)
        self.log_text = scrolledtext.ScrolledText(log_frame, height=10, state="disabled", bg="#f0f0f0",
                                                  font=("Consolas", 9))
        self.log_text.pack(fill="both", expand=True)

    def load_users(self):
        users = self.user_manager.get_all_users()
        user_list = [user['name'] for user in users]
        self.user_combobox['values'] = user_list
        
        if user_list:
            self.user_combobox.set('')
        else:
            self.user_combobox.set('')
        
        self.lbl_user_count.config(text=f"已注册用户：{len(users)} 人")
        self.logger.info(f"已加载 {len(users)} 个用户")

    def open_user_management_window(self):
        management_window = UserManagementWindow(
            self.root,
            self.user_manager,
            self.on_users_changed
        )

    def on_users_changed(self):
        self.load_users()
        self.logger.success("用户数据已更新")

    def on_user_select(self, event):
        selection = self.user_combobox.get()
        if selection:
            users = self.user_manager.get_all_users()
            user = next((u for u in users if u['name'] == selection), None)
            
            if user:
                self.selected_user_id = user['user_id']
                self.ref_audio_file = Path(user['audio_file'])
                self.ref_text_content = user['reference_text']
                
                self.lbl_selected_user.config(text=f"已选择：{user['name']}", foreground="green")
                self.logger.info(f"已选择用户：{user['name']}")
                self.logger.info(f"参考文本：{self.ref_text_content}")
                
                self.check_ready()
            else:
                self.selected_user_id = None
                self.ref_audio_file = None
                self.ref_text_content = ""
                self.lbl_selected_user.config(text="未选择用户", foreground="gray")
                self.check_ready()
        else:
            self.selected_user_id = None
            self.ref_audio_file = None
            self.ref_text_content = ""
            self.lbl_selected_user.config(text="未选择用户", foreground="gray")
            self.check_ready()

    def check_ready(self):
        has_user = self.selected_user_id is not None
        has_audio = self.ref_audio_file is not None

        if has_user and has_audio:
            if self.btn_synth.cget('state') == 'disabled':
                self.logger.success("所有条件满足：准备就绪！")
            self.btn_synth.config(state="normal")
        else:
            self.btn_synth.config(state="disabled")

    def load_model_bg(self):
        threading.Thread(target=self.load_model_core, daemon=True).start()

    def load_model_core(self):
        try:
            self.logger.info("加载模型中...")

            success = self.model_loader.load_model(progress_callback=self.logger.log)

            if success:
                self.logger.success("模型加载成功！")
                self.check_ready()
            else:
                self.logger.error("模型加载失败")
                messagebox.showerror("错误", "模型加载失败")

        except Exception as e:
            self.logger.error(f"模型加载失败：{e}")
            messagebox.showerror("错误", str(e))

    def start_synth(self):
        if not self.selected_user_id:
            messagebox.showerror("错误", "请先选择用户")
            return

        if not self.ref_text_content:
            messagebox.showerror("错误", "参考文本为空")
            return

        gen_text = self.text_input.get("1.0", "end").strip()
        if not gen_text or gen_text == "请输入你想让AI说的话...":
            messagebox.showwarning("提示", "请输入合成文本")
            return

        self.btn_synth.config(state="disabled")
        self.logger.info(f"开始音色克隆合成...")
        users = self.user_manager.get_all_users()
        current_user = next((u for u in users if u['user_id'] == self.selected_user_id), None)
        user_name = current_user['name'] if current_user else "未知用户"
        self.logger.info(f"用户：{user_name}")
        self.logger.info(f"参考文本：{self.ref_text_content}")
        self.logger.info(f"目标文本：{gen_text[:20]}...")

        threading.Thread(target=self.synth_core, args=(gen_text,), daemon=True).start()

    def synth_core(self, text):
        try:
            self.logger.info("推理中 (这可能需要几十秒)...")
            wav, sr_out = self.model_loader.infer(
                ref_audio=str(self.ref_audio_file),
                ref_text=self.ref_text_content,
                gen_text=text
            )

            self.result_audio_data = wav
            self.result_sr = sr_out
            self.logger.success("合成完成！")

            self.root.after(0, lambda: self.btn_play_res.config(state="normal"))
            self.root.after(0, lambda: self.btn_save_res.config(state="normal"))
            self.logger.info("自动播放结果...")
            sd.play(wav, sr_out)

        except Exception as e:
            self.logger.error(f"合成失败：{str(e)}")
            import traceback
            self.logger.error(traceback.format_exc())
            messagebox.showerror("合成失败", str(e))
        finally:
            self.root.after(0, lambda: self.btn_synth.config(state="normal"))

    def play_res(self):
        if hasattr(self, 'result_audio_data') and hasattr(self, 'result_sr'):
            sd.play(self.result_audio_data, self.result_sr)
            self.logger.info("播放结果")

    def save_res(self):
        if hasattr(self, 'result_audio_data') and hasattr(self, 'result_sr'):
            default_path = GENERATED_AUDIO_DIR / f"synth_{int(time.time())}.wav"
            path = filedialog.asksaveasfilename(
                initialdir=str(GENERATED_AUDIO_DIR),
                defaultextension=".wav",
                filetypes=[("WAV音频", "*.wav")],
                initialfile=str(default_path)
            )
            if path:
                try:
                    sf.write(path, self.result_audio_data, self.result_sr)
                    self.logger.info(f"已保存：{path}")
                    messagebox.showinfo("成功", "保存成功")
                except Exception as e:
                    self.logger.error(f"保存失败：{e}")
                    messagebox.showerror("保存失败", str(e))


os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
os.makedirs(VOCOS_LOCAL_DIR, exist_ok=True)
os.makedirs(USER_DATA_DIR, exist_ok=True)
os.makedirs(GENERATED_AUDIO_DIR, exist_ok=True)

os.environ['HF_HOME'] = str(MODEL_CACHE_DIR)
os.environ['XDG_CACHE_HOME'] = str(MODEL_CACHE_DIR)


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
