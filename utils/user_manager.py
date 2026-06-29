import json
import os
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

from config import USERS_DIR, USER_INFO_FILE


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
            import shutil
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
            import shutil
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
            import shutil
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