import importlib
import importlib.metadata
import pathlib

sp = pathlib.Path(r"D:\softsoft_ware\Anaconda_app\envs\SCOPE\Lib\site-packages")
print("tilde dirs:", [p.name for p in sp.iterdir() if p.name.startswith("~")])

broken = []
seen = set()
for dist in importlib.metadata.distributions():
    name = dist.metadata["Name"]
    top_txt = dist.read_text("top_level.txt")
    mods = [m.strip() for m in top_txt.splitlines() if m.strip()] if top_txt else [name.replace("-", "_").lower()]
    for mod in mods:
        if mod in seen:
            continue
        seen.add(mod)
        try:
            m = importlib.import_module(mod)
            if getattr(m, "__file__", None) is None:
                broken.append((name, mod, "namespace/no __file__"))
        except Exception as e:
            broken.append((name, mod, f"{type(e).__name__}: {e}"))

for item in broken:
    print("BROKEN:", item)
print("Total broken:", len(broken))