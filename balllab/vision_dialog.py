"""Session-only API settings. Never writes a key to disk."""
import tkinter as tk
from tkinter import ttk, messagebox
from .vision_api import VisionSettings, endpoint


class VisionConfigDialog(tk.Toplevel):
    def __init__(self,parent,settings):
        super().__init__(parent)
        self.title('AI 自动标点 · OpenAI 兼容接口')
        self.result = None
        self.resizable(False,False)
        body = ttk.Frame(self,padding=18)
        body.pack(fill='both',expand=True)
        self.variables = {}
        fields = [('base_url','服务地址（含 /v1）',settings.base_url),
                  ('model','视觉模型名',settings.model),('api_key','API Key（仅本次运行）',settings.api_key),
                  ('target','目标描述',settings.target),('timeout','超时 / 秒',str(settings.timeout)),
                  ('max_edge','上传图片最长边',str(settings.max_edge))]
        for i,(key,label,value) in enumerate(fields):
            ttk.Label(body,text=label).grid(row=i,column=0,sticky='w',padx=4,pady=7)
            var = tk.StringVar(value=value)
            self.variables[key] = var
            ttk.Entry(body,textvariable=var,width=65,show='*' if key=='api_key' else '').grid(row=i,column=1,sticky='ew',pady=7)
        ttk.Label(body,text='使用 /chat/completions + image_url；模型必须支持图片输入。\n每次点击标点仅发1张首帧，会产生服务商费用；需逐次确认。\n不保存 Key、不自动重试、不在导出参数中记录 Key。\nAI 仅辅助首帧定位；不代表逐帧AI跟踪或准确率保证。',foreground='#64748b').grid(row=6,column=0,columnspan=2,sticky='w',pady=12)
        ttk.Button(body,text='应用（不发送请求）',command=self.apply).grid(row=7,column=1,sticky='e')
        ttk.Button(body,text='取消',command=self.destroy).grid(row=7,column=0,sticky='w')
        self.transient(parent)
        self.grab_set()

    def apply(self):
        try:
            values = {k:v.get().strip() for k,v in self.variables.items()}
            values['timeout'] = float(values['timeout'])
            values['max_edge'] = int(values['max_edge'])
            settings = VisionSettings(**values)
            endpoint(settings)
        except (ValueError,TypeError) as exc:
            messagebox.showerror('配置无效',str(exc),parent=self)
            return
        self.result = settings
        self.destroy()
