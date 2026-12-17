"""Fake tkinter for logic tests where Tk is not installed. Variables, traces, callbacks and canvases behave
like the real thing closely enough to drive liquid_mirror_tk.SimTab; nothing is drawn."""
class TclError(Exception): pass

_after = []
def run_after():
    n = 0
    while _after:
        _, fn = _after.pop(0); fn(); n += 1
    return n

class Variable:
    _cls_default = ""
    def __init__(self, master=None, value=None, name=None):
        self._v = self._cls_default if value is None else value; self._cbs = []
    def get(self): return self._v
    def set(self, v):
        self._v = self._coerce(v)
        for cb in list(self._cbs): cb("name", "", "write")
    def _coerce(self, v): return v
    def trace_add(self, mode, cb): self._cbs.append(cb)
class StringVar(Variable):
    _cls_default = ""
    def _coerce(self, v): return str(v)
class DoubleVar(Variable):
    _cls_default = 0.0
    def _coerce(self, v): return float(v)
class IntVar(Variable):
    _cls_default = 0
    def _coerce(self, v): return int(v)
class BooleanVar(Variable):
    _cls_default = False
    def _coerce(self, v): return bool(v)

class _TkCall:
    calls = []; fail = False
    def call(self, *a):
        _TkCall.calls.append(a)
        if _TkCall.fail: raise TclError("bad window path name")

class _W:
    tk = _TkCall()
    def __init__(self, master=None, **kw):
        self.master = master; self.kw = dict(kw); self.bindings = {}; self._state = set(); self._w, self._h = 760, 420
        self.children = []
        if master is not None and hasattr(master, "children"): master.children.append(self)
    def configure(self, **kw): self.kw.update(kw)
    config = configure
    def cget(self, k): return self.kw.get(k)
    def __setitem__(self, k, v): self.kw[k] = v
    def __getitem__(self, k): return self.kw[k]
    def pack(self, *a, **k): pass
    def grid(self, *a, **k): pass
    def place(self, *a, **k): pass
    def columnconfigure(self, *a, **k): pass
    def rowconfigure(self, *a, **k): pass
    def bind(self, seq, fn=None, add=None): self.bindings[seq] = fn
    def bind_all(self, seq, fn=None, add=None): self.bindings["all:" + seq] = fn
    def unbind_all(self, seq): self.bindings.pop("all:" + seq, None)
    def after(self, ms, fn=None, *a):
        _after.append((ms, fn)); return len(_after)
    def after_cancel(self, i): pass
    def winfo_width(self): return self._w
    def winfo_height(self): return self._h
    def state(self, spec=None):
        if spec is None: return tuple(self._state)
        for s in spec:
            if s.startswith("!"): self._state.discard(s[1:])
            else: self._state.add(s)
    def destroy(self): pass
    def winfo_children(self): return list(self.children)
    def winfo_class(self): return type(self).__name__
    def withdraw(self): self.withdrawn = True
    def deiconify(self): self.withdrawn = False
    def lift(self, *a): pass
    def overrideredirect(self, b=None): pass
    def geometry(self, g=None): pass
    def title(self, t=None): self._title = t
    def update(self): pass
    def update_idletasks(self): pass
    def winfo_screenwidth(self): return 1920
    def winfo_screenheight(self): return 1080
    def option_add(self, pat, val, *a): self.__dict__.setdefault("options", {})[pat] = val
    def transient(self, *a): pass
    def grab_set(self): pass
    def resizable(self, *a): pass
    def protocol(self, *a): pass
    def mainloop(self): pass
    def attributes(self, *a):
        self.__dict__.setdefault('attrs', {})[a[0]] = a[1] if len(a) > 1 else None

class Canvas(_W):
    def __init__(self, master=None, **kw): super().__init__(master, **kw); self.items = []
    def delete(self, *a): self.items = []
    def _add(self, kind, args, kw): self.items.append((kind, args, kw)); return len(self.items)
    def create_line(self, *a, **k): return self._add("line", a, k)
    def create_polygon(self, *a, **k): return self._add("polygon", a, k)
    def create_rectangle(self, *a, **k): return self._add("rectangle", a, k)
    def create_text(self, *a, **k): return self._add("text", a, k)
    def create_image(self, *a, **k): return self._add("image", a, k)
    def create_window(self, *a, **k): return 1
    def itemconfigure(self, *a, **k): pass
    def bbox(self, *a): return (0, 0, 10, 10)
    def yview(self, *a): pass
    def yview_scroll(self, *a): pass
    def count(self, kind): return sum(1 for i in self.items if i[0] == kind)

TkVersion = 8.6
class PhotoImage(_W):
    n = 0; fail = False
    def __init__(self, master=None, **kw):
        if PhotoImage.fail: raise TclError("image type png unknown")
        super().__init__(master, **kw); PhotoImage.n += 1; self.name = f"pyimage{PhotoImage.n}"
    def __str__(self): return self.name
class Tk(_W): pass
class Toplevel(_W):
    created = []
    def __init__(self, master=None, **kw): super().__init__(master, **kw); self.destroyed = False; self.geom = ""; self.overridden = None; Toplevel.created.append(self)
    def destroy(self): self.destroyed = True
    def geometry(self, g=None):
        if g is not None: self.geom = g
        return self.geom
    def overrideredirect(self, b=None): self.overridden = b
class Menu(_W):
    def __init__(self, master=None, **kw): super().__init__(master, **kw); self.items = []
    def add_command(self, **kw): self.items.append(("command", kw))
    def add_cascade(self, **kw): self.items.append(("cascade", kw))
    def add_radiobutton(self, **kw): self.items.append(("radiobutton", kw))
    def add_separator(self, **kw): self.items.append(("separator", kw))
class Frame(_W): pass
class Label(_W): pass
class Text(_W): pass
