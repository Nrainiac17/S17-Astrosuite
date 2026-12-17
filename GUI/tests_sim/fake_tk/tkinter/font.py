FAMILIES = ["DejaVu Sans", "Liberation Sans", "Noto Sans"]
CONFIGURED = {}
class _F:
    def __init__(self, name): self.name = name
    def configure(self, **kw): CONFIGURED.setdefault(self.name, {}).update(kw)
def families(root=None): return tuple(FAMILIES)
def nametofont(name): return _F(name)
