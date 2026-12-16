# -*- coding: utf-8 -*-
"""Fit WOLCA to HSES 2024 and 2025 (settings of the paper, Section 3).
Usage: python code/run_wolca.py 2024   |   python code/run_wolca.py 2025"""
import os, sys, pickle, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blca
from paths import B
year = int(sys.argv[1]); seed = {2024: 31, 2025: 51}[year]
d = pd.read_csv(B + f"data/hh_{year}.csv")
G = [c for c in d.columns if c.endswith("_cat")]
X = d[G].values.astype(np.int64); w = d.hhweight.values
t = time.time()
f0 = blca.fit_lca(X, w=w, K=30, n_iter=3000, burn=1500, thin=3, seed=seed)          # adaptive stage, alpha = 1/K
Kh, nk = blca.choose_K(f0)
print(year, "adaptive", round(time.time() - t), "s; K* =", Kh, "dist", np.bincount(nk).tolist(), flush=True)
f = blca.fit_lca(X, w=w, K=Kh, alpha=1.0, n_iter=6000, burn=3000, thin=3, seed=seed + 1)   # fixed stage
f = blca.order_by_size(blca.relabel(f))
f["K_adaptive_dist"] = np.bincount(nk).tolist()
f = blca.variance_adjust(f, "unsup", X, w, d.strata.values, d.psu.values)            # Williams & Savitsky (2021)
print(year, "pi", f["pi"].mean(0).round(3), f["adj_info"], flush=True)
pickle.dump(f, open(B + f"out/wolca{year}.pkl", "wb"))
