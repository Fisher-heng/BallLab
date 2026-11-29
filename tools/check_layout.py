from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from balllab.app import BallLab
app = BallLab()
app.geometry('1100x640')
app.update()
pending = list(app.winfo_children())
while pending:
    widget = pending.pop()
    pending.extend(widget.winfo_children())
    if widget.winfo_class()=='TButton':
        y = widget.winfo_rooty()-app.winfo_rooty()
        print(widget.cget('text'), 'y=',y,'height=',widget.winfo_height(),'mapped=',widget.winfo_ismapped(),'inside=',y+widget.winfo_height()<=app.winfo_height())
buttons = []
pending = list(app.winfo_children())
while pending:
    widget = pending.pop()
    pending.extend(widget.winfo_children())
    if widget.winfo_class()=='TButton':
        buttons.append(widget)
for text in ['开始 / 重新分析全部','自动配平','全时段']:
    button = next(w for w in buttons if w.cget('text')==text)
    assert button.winfo_ismapped() and button.winfo_height()>20, text
    assert 0 <= button.winfo_rooty()-app.winfo_rooty() <= app.winfo_height()-button.winfo_height(), text
app.sidebar_canvas.yview_moveto(1)
app.update()
button = next(w for w in buttons if w.cget('text')=='批量导出已完成视频')
assert 0 <= button.winfo_rooty()-app.winfo_rooty() <= app.winfo_height()-button.winfo_height()
app.destroy()
print('Low-resolution layout passed: 1100x640, time controls + start visible; export reachable by sidebar scroll.')
