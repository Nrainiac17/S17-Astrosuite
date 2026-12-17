from . import _W, TclError
class Frame(_W): pass
class LabelFrame(_W): pass
class Label(_W): pass
class Scrollbar(_W):
    def set(self, *a): pass
class Button(_W):
    def __init__(self, master=None, **kw): super().__init__(master, **kw); self.command = kw.get("command")
    def invoke(self):
        if self.command: self.command()
class Checkbutton(_W):
    def __init__(self, master=None, **kw): super().__init__(master, **kw); self.var = kw.get("variable"); self.command = kw.get("command")
    def toggle(self):
        self.var.set(not self.var.get())
        if self.command: self.command()
class Combobox(_W):
    def __init__(self, master=None, **kw): super().__init__(master, **kw); self.var = kw.get("textvariable"); self.values = kw.get("values")
    def winfo_class(self): return "TCombobox"
class Spinbox(_W):
    def __init__(self, master=None, **kw): super().__init__(master, **kw); self.var = kw.get("textvariable")
class Scale(_W):
    def __init__(self, master=None, **kw): super().__init__(master, **kw); self.var = kw.get("variable"); self.command = kw.get("command")
    def user_move(self, v):        # what happens when the user drags the slider
        self.var.set(v)
        if self.command: self.command(str(v))
class Notebook(_W):
    def __init__(self, master=None, **kw): super().__init__(master, **kw); self.tabs = []; self._cur = 0
    def add(self, frame, text=""): self.tabs.append(text)
    def index(self, what): return self._cur
    def select(self, i=None):
        if i is None: return self._cur
        self._cur = i
        fn = self.bindings.get("<<NotebookTabChanged>>")
        if fn: fn(None)
class Treeview(_W):
    def __init__(self, master=None, **kw): super().__init__(master, **kw); self.rows = []
    def heading(self, *a, **k): pass
    def column(self, *a, **k): pass
    def insert(self, parent, index, values=()): self.rows.append(tuple(values)); return str(len(self.rows) - 1)
    def delete(self, *items): self.rows = []
    def get_children(self): return [str(i) for i in range(len(self.rows))]
    def item(self, iid, opt): return self.rows[int(iid)]
    def identify_row(self, y): return str(int(y)) if 0 <= int(y) < len(self.rows) else ""

class Separator(_W): pass
class Progressbar(_W): pass
class Style:
    calls = []; fail = False; themes = []
    def __init__(self, master=None): pass
    def theme_use(self, name=None):
        Style.themes.append(name)
        if Style.fail: raise TclError("no such theme")
    def configure(self, name, **kw):
        if Style.fail: raise TclError("bad option")
        Style.calls.append(("configure", name, kw))
    def map(self, name, **kw):
        if Style.fail: raise TclError("bad option")
        Style.calls.append(("map", name, kw))
    elements = []; layouts = {}; elem_fail = False
    def element_create(self, name, etype, *a, **k):
        if Style.elem_fail: raise TclError("element create failed")
        Style.elements.append((name, etype, a, k))
    def layout(self, name, spec=None):
        if spec is not None: Style.layouts[name] = spec
        return Style.layouts.get(name)
    def lookup(self, name, opt): return "#d4d0c8"
