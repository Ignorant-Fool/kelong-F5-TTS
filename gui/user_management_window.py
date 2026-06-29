import tkinter as tk
from tkinter import ttk, messagebox
from .user_registration_window import UserRegistrationWindow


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