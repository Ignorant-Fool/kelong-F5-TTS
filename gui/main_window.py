import os
import time
import threading
import numpy as np
import sounddevice as sd
import soundfile as sf
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
from pathlib import Path

from config import TARGET_SR, DEVICE, GENERATED_AUDIO_DIR
from utils import AudioProcessor, VocabManager, ModelLoader, Logger, UserManager
from .user_management_window import UserManagementWindow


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
