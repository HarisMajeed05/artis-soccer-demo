"""List every global a torch checkpoint would import when loaded, without loading it."""
import pickletools, sys, zipfile
BAD = ("os", "posix", "nt", "subprocess", "builtins", "socket", "shutil", "sys", "importlib", "requests", "urllib", "pty", "ctypes", "runpy", "pickle", "marshal", "webbrowser", "http")
for path in sys.argv[1:]:
    z = zipfile.ZipFile(path)
    pkl = [n for n in z.namelist() if n.endswith("data.pkl")][0]
    globs, strs = set(), []
    for op, arg, _ in pickletools.genops(z.read(pkl)):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
            strs.append(arg)
        elif op.name == "GLOBAL":
            globs.add(tuple(arg.split(" ", 1)))
        elif op.name == "STACK_GLOBAL" and len(strs) >= 2:
            globs.add((strs[-2], strs[-1]))
    mods = sorted({m for m, _ in globs})
    flagged = sorted(f"{m}.{n}" for m, n in globs if m.split(".")[0] in BAD)
    print(f"{path}: {len(globs)} globals, modules: {[m for m in mods][:14]}{'...' if len(mods) > 14 else ''}")
    print("   FLAGGED:", flagged if flagged else "none")
