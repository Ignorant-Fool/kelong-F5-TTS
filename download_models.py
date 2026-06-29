"""
模型下载脚本 — 从 ModelScope 下载 F5-TTS 模型和 Vocoder 声码器

使用方法:
    python download_models.py

下载内容:
    - F5-TTS 主模型 (model_1250000.safetensors, ~1.3 GB)
    - Vocoder 声码器 (vocos-mel-24khz/, ~55 MB)
    - 词汇表 (vocab.txt)
    - 模型配置 (configuration.json)

模型来源: https://www.modelscope.cn/models/SWivid/F5-TTS_Emilia-ZH-EN
"""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
MODEL_DIR = BASE_DIR / "F5-TTS_Emilia-ZH-EN"


def download_via_modelscope():
    """通过 ModelScope SDK 下载模型（推荐方式）"""
    try:
        from modelscope import snapshot_download
    except ImportError:
        print("❌ 未安装 modelscope，请先运行: pip install modelscope")
        return False

    print("📥 正在从 ModelScope 下载 F5-TTS 模型...")
    print("   模型大小约 1.3 GB，请耐心等待...")
    print()

    try:
        # 下载到临时目录，然后移动到目标位置
        temp_dir = snapshot_download(
            "SWivid/F5-TTS_Emilia-ZH-EN",
            cache_dir=str(BASE_DIR / ".model_cache"),
        )
        temp_path = Path(temp_dir)

        # 复制文件到模型目录
        import shutil

        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        for item in temp_path.iterdir():
            if item.name == ".msc" or item.name == ".mv":
                continue
            dest = MODEL_DIR / item.name
            if item.is_dir():
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(item, dest)
                print(f"   ✅ 已复制目录: {item.name}")
            else:
                shutil.copy2(item, dest)
                print(f"   ✅ 已复制文件: {item.name}")

        # 清理临时缓存
        shutil.rmtree(temp_dir, ignore_errors=True)

        print()
        print("🎉 模型下载完成！")
        _verify_files()
        return True

    except Exception as e:
        print(f"❌ 下载失败: {e}")
        return False


def download_via_git():
    """通过 Git LFS 从 ModelScope 下载模型（备选方式）"""
    import subprocess

    print("📥 正在通过 Git 克隆模型仓库...")
    print("   模型大小约 1.3 GB，请耐心等待...")
    print()

    # 检查 git 是否可用
    try:
        subprocess.run(["git", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ 未找到 Git，请先安装 Git")
        return False

    # 检查 git-lfs 是否可用
    try:
        subprocess.run(["git", "lfs", "version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("⚠️  未检测到 Git LFS，尝试安装...")
        subprocess.run(["git", "lfs", "install"], check=False)

    repo_url = "https://www.modelscope.cn/SWivid/F5-TTS_Emilia-ZH-EN.git"
    temp_dir = BASE_DIR / ".model_clone_temp"

    try:
        if temp_dir.exists():
            import shutil
            shutil.rmtree(temp_dir)

        result = subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(temp_dir)],
            check=True,
        )

        # 移动文件
        import shutil
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        for item in temp_path.iterdir():
            if item.name == ".git" or item.name == ".msc" or item.name == ".mv":
                continue
            dest = MODEL_DIR / item.name
            if item.is_dir():
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(item, dest)
            else:
                shutil.copy2(item, dest)

        shutil.rmtree(temp_dir, ignore_errors=True)

        print()
        print("🎉 模型下载完成！")
        _verify_files()
        return True

    except Exception as e:
        print(f"❌ 下载失败: {e}")
        return False


def _verify_files():
    """验证模型文件完整性"""
    print()
    print("🔍 验证文件完整性...")

    files_to_check = [
        ("F5-TTS 主模型", MODEL_DIR / "model_1250000.safetensors"),
        ("词汇表", MODEL_DIR / "vocab.txt"),
        ("模型配置", MODEL_DIR / "configuration.json"),
        ("Vocoder 配置", MODEL_DIR / "vocos-mel-24khz" / "config.yaml"),
        ("Vocoder 模型", MODEL_DIR / "vocos-mel-24khz" / "pytorch_model.bin"),
    ]

    all_ok = True
    for name, path in files_to_check:
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"   ✅ {name}: {path.name} ({size_mb:.1f} MB)")
        else:
            print(f"   ❌ {name}: 缺失 ({path})")
            all_ok = False

    if all_ok:
        print()
        print("✅ 所有模型文件完整，可以运行程序了！")
    else:
        print()
        print("⚠️  部分文件缺失，请重新下载或手动补充")


if __name__ == "__main__":
    print("=" * 60)
    print("  F5-TTS 音色克隆 — 模型下载工具")
    print("=" * 60)
    print()

    # 检查模型是否已存在
    if (MODEL_DIR / "model_1250000.safetensors").exists():
        print("⚠️  检测到模型文件已存在")
        response = input("是否重新下载？(y/N): ").strip().lower()
        if response != "y":
            print("已取消下载。")
            sys.exit(0)

    # 优先使用 ModelScope SDK
    success = download_via_modelscope()

    if not success:
        print()
        print("💡 备选方案: 尝试通过 Git 下载...")
        success = download_via_git()

    if not success:
        print()
        print("=" * 60)
        print("📖 手动下载说明:")
        print("   1. 访问 https://www.modelscope.cn/models/SWivid/F5-TTS_Emilia-ZH-EN")
        print("   2. 下载所有文件")
        print("   3. 将文件放入 F5-TTS_Emilia-ZH-EN/ 目录")
        print("=" * 60)
        sys.exit(1)

    sys.exit(0)
