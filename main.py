"""Application / PyInstaller entry point."""
import sys
import traceback
from pathlib import Path

if __name__ == '__main__':
    try:
        if len(sys.argv) == 3 and sys.argv[1] == '--smoke-test':
            from balllab.app import BallLab
            app = BallLab()
            app.withdraw()
            app.update()
            app.destroy()
            Path(sys.argv[2]).write_text('OK: packaged GUI initialized and closed', encoding='utf-8')
        elif len(sys.argv) >= 2 and sys.argv[1] in ('--truth-tool', '--truth-smoke-test'):
            import tkinter as tk
            from tools.annotate_truth import App
            root = tk.Tk()
            App(root)
            if sys.argv[1] == '--truth-smoke-test' and len(sys.argv) == 3:
                root.withdraw()
                root.update()
                root.destroy()
                Path(sys.argv[2]).write_text('OK: truth GUI initialized and closed', encoding='utf-8')
            elif sys.argv[1] == '--truth-tool' and len(sys.argv) == 2:
                root.mainloop()
            else:
                root.destroy()
                raise ValueError('标注工具参数无效')
        else:
            from balllab.app import main
            main()
    except Exception:
        error = traceback.format_exc()
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror('小球轨迹实验室启动失败', error)
            root.destroy()
        except Exception:
            print(error, file=sys.stderr)
        sys.exit(1)
