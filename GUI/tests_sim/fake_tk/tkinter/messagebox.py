LOG = []
def showerror(title, msg): LOG.append(("error", msg))
def showwarning(title, msg): LOG.append(("warn", msg))
def showinfo(title, msg): LOG.append(("info", msg))
