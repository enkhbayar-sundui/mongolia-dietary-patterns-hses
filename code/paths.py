import os
ROOT = os.environ.get("HSES_LCA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = ROOT.rstrip("/\\") + "/"
for _d in ("data", "out", "results", "paper/fig"):
    os.makedirs(os.path.join(ROOT, _d), exist_ok=True)
