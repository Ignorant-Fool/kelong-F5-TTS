# 🎙️ F5-TTS 音色克隆

基于 [F5-TTS](https://github.com/SWivid/F5-TTS) 的中文音色克隆 GUI 应用，支持多用户管理、参考音频录制/上传和本地推理。

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Model](https://img.shields.io/badge/Model-CC--BY--NC--4.0-lightgrey.svg)](https://www.modelscope.cn/models/SWivid/F5-TTS_Emilia-ZH-EN)

## ✨ 功能特性

- 🎤 **音色克隆** — 使用 F5-TTS 模型从参考音频合成语音
- 👥 **多用户管理** — 支持注册多个用户的音色，快速切换
- 🎛️ **GUI 界面** — 基于 tkinter 的简洁图形界面
- ⚡ **本地推理** — 模型完全本地运行，无需联网
- 📝 **中英文支持** — 支持中英文混合文本合成
- 🔊 **即时预览** — 合成完成后自动播放结果

## 📁 项目结构

```
kelong-F5-TTS/
├── main.py                      # 程序入口
├── config.py                    # 全局配置
├── download_models.py           # 模型下载脚本
├── requirements.txt             # Python 依赖
├── LICENSE                      # 开源协议
│
├── gui/                         # GUI 模块
│   ├── __init__.py
│   ├── main_window.py           # 主窗口
│   ├── user_management_window.py # 用户管理窗口
│   └── user_registration_window.py # 用户注册窗口
│
├── utils/                       # 工具模块
│   ├── __init__.py
│   ├── audio_processor.py       # 音频处理
│   ├── logger.py                # 日志工具
│   ├── model_loader.py          # 模型加载与推理
│   ├── user_manager.py          # 用户管理
│   └── vocab_manager.py         # 词汇表管理
│
├── F5-TTS_Emilia-ZH-EN/         # 模型目录（需手动下载）
│   ├── model_1250000.safetensors  # F5-TTS 模型权重 (~1.3 GB)
│   ├── vocab.txt                  # 词汇表
│   ├── configuration.json         # 模型配置
│   └── vocos-mel-24khz/          # Vocoder 声码器
│
├── user_data/                    # 用户数据（不参与版本控制）
│   ├── users.json.example       # 用户数据模板
│   └── users/                   # 用户音频文件
│
└── generated_audio/              # 合成输出（不参与版本控制）
```

## 🚀 快速开始

### 1. 环境要求

- Python 3.11+
- 推荐 CUDA 11.8 / 12.1（GPU 推理更快），也支持 CPU

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

如需 GPU 加速，安装 CUDA 版 PyTorch：

```bash
# CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### 3. 下载模型

```bash
python download_models.py
```

模型将从 [ModelScope](https://www.modelscope.cn/models/SWivid/F5-TTS_Emilia-ZH-EN) 下载（约 1.3 GB），请耐心等待。

> **备选方式：** 也可以手动下载模型文件，将所有文件放入 `F5-TTS_Emilia-ZH-EN/` 目录。

### 4. 运行

```bash
python main.py
```

程序启动后会自动加载模型，首次加载可能需要几十秒。

## 📖 使用流程

1. **注册用户** — 点击「👥 用户管理」→「注册新用户」，录入 3–10 秒参考音频
2. **选择用户** — 在主窗口下拉列表中选择已注册的用户
3. **输入文本** — 在文本框中输入要合成的文本（支持中英文混合）
4. **合成语音** — 点击「🚀 开始音色克隆」，等待合成完成
5. **保存结果** — 点击「💾 保存结果」保存合成的音频文件

## ⚙️ 配置说明

在 `config.py` 中可调整以下参数：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `DEVICE` | 推理设备 | 自动检测 CUDA/CPU |
| `TARGET_SR` | 音频采样率 | 24000 Hz |
| `INFERENCE_CONFIG.speed` | 合成速度 | 1.0 |
| `INFERENCE_CONFIG.nfe_step` | 推理步数 | 50 |
| `INFERENCE_CONFIG.cfg_strength` | CFG 强度 | 1.0 |

## ❓ 常见问题

**Q: 模型加载失败？**
A: 确保 `F5-TTS_Emilia-ZH-EN/` 目录包含完整的模型文件。运行 `python download_models.py` 重新下载。

**Q: 合成结果是乱码？**
A: 检查词汇表文件 `vocab.txt` 是否存在，或重新下载模型。

**Q: 可以使用 CPU 吗？**
A: 可以，程序会自动检测并使用 CPU（推理速度较慢）。也可在 `config.py` 中手动设置 `DEVICE = "cpu"`。

**Q: 参考音频有什么要求？**
A: 建议 3–10 秒的清晰语音，背景安静，WAV 格式。

## 📄 许可证

本项目代码采用 [MIT License](LICENSE)。

使用的 F5-TTS 模型基于 [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) 协议，来源：[ModelScope](https://www.modelscope.cn/models/SWivid/F5-TTS_Emilia-ZH-EN)。

## 🙏 致谢

- [F5-TTS](https://github.com/SWivid/F5-TTS) — 出色的流匹配 TTS 模型
- [Vocos](https://github.com/gemelo-ai/vocos) — 高质量神经声码器
- [ModelScope](https://modelscope.cn) — 模型托管平台
