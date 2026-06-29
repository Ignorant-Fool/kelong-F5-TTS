import os
import time
import threading
import numpy as np
import sounddevice as sd
import soundfile as sf
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path

from config import TARGET_SR, REFERENCE_TEXTS
from utils import AudioProcessor, Logger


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
            import tempfile
            import shutil
            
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