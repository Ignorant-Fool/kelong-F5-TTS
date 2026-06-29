# user_data 目录

此目录存储用户数据和参考音频。

## 结构

```
user_data/
├── users.json          # 用户信息数据库（自动生成，不参与版本控制）
├── users.json.example  # 用户数据模板（参与版本控制）
└── users/              # 用户音频文件目录（不参与版本控制）
    └── <user_id>/
        └── <user_id>.wav
```

## 说明

- `users.json` 由程序自动生成和管理，首次运行程序时会自动创建
- `users/` 目录存储每个注册用户的参考音频文件
- 用户数据包含个人语音信息，请不要提交到 Git 仓库

## 模板

如需手动创建用户数据文件，可参考 `users.json.example` 的格式。
