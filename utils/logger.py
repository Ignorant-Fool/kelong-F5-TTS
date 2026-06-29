import time
from typing import Optional
from tkinter import scrolledtext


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
