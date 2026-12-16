# -*- coding: utf-8 -*-
"""Statistics for the arXiv paper (WOLCA only). Reference model: WOLCA 2024 (seed 31); replication: WOLCA 2025 (seed 51)."""
import os, sys, json, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blca
from scipy.optimize import linear_sum_assignment
from paths import B
d4 = pd.read_csv(B + "data/hh_2024.csv"); d5 = pd.read_csv(B + "data/hh_2025.csv")
G = [c for c in d4.columns if c.endswith("_cat")]
EN = {"G01": "Flour", "G02": "Bread", "G03": "Noodles, pasta", "G04": "Rice", "G05": "Pastries, biscuits, snacks",
      "G06": "Mutton, goat meat", "G07": "Beef", "G08": "Horse, camel meat", "G09": "Dried meat (borts), offal, game",
      "G10": "Poultry, pork, fish", "G11": "Processed meat, ready meals", "G13": "Milk, yoghurt, dairy (industrial)",
      "G14": "Traditional dairy products", "G15": "Airag (fermented mare's milk)", "G16": "Eggs", "G17": "Animal fats",
      "G18": "Vegetable oil, margarine", "G19": "Fruit", "G20": "Nuts, legumes", "G21": "Potatoes",
      "G22": "Staple vegetables", "G23": "Other fresh vegetables", "G24": "Canned, processed vegetables",
      "G26": "Sugar, confectionery", "G27": "Condiments, sauces", "G29": "Tea, coffee", "G30": "Sugary drinks, juices",
      "G31": "Alcoholic beverages", "G32": "Food prepared away from home"}
GN = [EN[g[:-4]] for g in G]; J = len(G)
X4 = d4[G].values.astype(np.int64); X5 = d5[G].values.astype(np.int64)
w4, st4, ps4 = d4.hhweight.values, d4.strata.values, d4.psu.values
w5, st5, ps5 = d5.hhweight.values, d5.strata.values, d5.psu.values
q = lambda a: [float(np.mean(a)), float(np.quantile(a, .025)), float(np.quantile(a, .975))]
def ess2(x):
    x = np.asarray(x, float); n = len(x); x = x - x.mean(); v = np.dot(x, x) / n
    f = np.fft.rfft(np.concatenate([x, np.zeros(n)])); ac = np.fft.irfft(f * np.conj(f))[:n] / n / v; tau = 1.0
    for t in range(1, n - 1, 2):
        p = ac[t] + ac[t + 1]
        if p < 0: break
        tau += 2 * p
    return float(n / tau)
def em_pi(theta, X, w, it=500):
    K = theta.shape[1]; pi = np.full(K, 1 / K); L = sum(np.log(theta[j][:, X[:, j]]).T for j in range(X.shape[1]))
    for _ in range(it):
        lp = np.log(pi)[None, :] + L; lp -= lp.max(1, keepdims=True); p = np.exp(lp); p /= p.sum(1, keepdims=True)
        pi = (w[:, None] * p).sum(0) / w.sum()
    return pi, p
R = {}
# ------------------------------------------------------------------ data
for y, d in ((2024, d4), (2025, d5)):
    lab = {1: "UB", 2: "aimag", 3: "rural"}
    rows = {}
    for h in sorted(d.strata.unique()):
        m = d.strata == h
        rows[int(h)] = dict(n=int(m.sum()), psu=int(d.psu[m].nunique()), pct_sample=float(100 * m.mean()),
                            pct_pop=float(100 * d.hhweight[m].sum() / d.hhweight.sum()), wmin=float(d.hhweight[m].min()), wmax=float(d.hhweight[m].max()))
    R[f"design_{y}"] = dict(n=len(d), psu=int(d.psu.nunique()), strata=rows, wmin=float(d.hhweight.min()), wmax=float(d.hhweight.max()))
    R[f"stamp_{y}"] = dict(n=int(d.food_stamp.sum()), pct=blca.design_mean(d.food_stamp.values, d.hhweight.values, d.strata.values, d.psu.values))
    R[f"loc_share_{y}"] = {int(k): float(100 * d.hhweight[d.location == k].sum() / d.hhweight.sum()) for k in (1, 2, 3, 4)}
    R[f"loc_n_{y}"] = {int(k): int((d.location == k).sum()) for k in (1, 2, 3, 4)}
# ------------------------------------------------------------------ WOLCA 2024
wo = pickle.load(open(B + "out/wolca2024.pkl", "rb")); K = wo["K"]
th = wo["theta"].mean(0); tha = wo["theta_adj"]
R["w24"] = dict(K=K, K_dist=wo["K_adaptive_dist"], adj=wo["adj_info"], n_draws=int(len(wo["pi"])),
                pi_adj=[q(wo["pi_adj"][:, k]) for k in range(K)], pi_unadj=[q(wo["pi"][:, k]) for k in range(K)],
                ess_pi=[ess2(wo["pi"][:, k]) for k in range(K)],
                width_ratio=[float(np.diff(np.quantile(wo["pi_adj"][:, k], [.025, .975]))[0] / np.diff(np.quantile(wo["pi"][:, k], [.025, .975]))[0]) for k in range(K)])
ess_th = [ess2(wo["theta"][:, j, k, r]) for j in range(J) for k in range(K) for r in range(4)]
R["w24"]["ess_theta_min"] = float(min(ess_th)); R["w24"]["ess_theta_median"] = float(np.median(ess_th))
EL = (th * np.arange(4)[None, None, :]).sum(-1); USE = 1 - th[:, :, 0]; HIGH = th[:, :, 3]
use_pop = np.array([np.average(X4[:, j] > 0, weights=w4) for j in range(J)])
prof = pd.DataFrame({"group": GN, "use_pop": use_pop})
for k in range(K):
    prof[f"E{k}"] = EL[:, k]; prof[f"use{k}"] = USE[:, k]; prof[f"high{k}"] = HIGH[:, k]
    lo = np.quantile(1 - tha[:, :, k, 0], .025, axis=0); hi = np.quantile(1 - tha[:, :, k, 0], .975, axis=0)
    prof[f"use{k}_lo"] = lo; prof[f"use{k}_hi"] = hi
prof.to_csv(B + "results/profiles2024.csv", index=False)
P = blca.class_probs(wo, X4, use_adj=True); np.save(B + "results/P2024.npy", P)
R["w24"]["assign_maxprob_median"] = float(np.median(P.max(1)))
R["w24"]["assign_maxprob_gt08"] = float(np.average(P.max(1) > 0.8, weights=w4))
R["w24"]["entropy_R2"] = float(1 - (-(P * np.log(np.clip(P, 1e-300, 1))).sum()) / (len(P) * np.log(K)))
R["w24"]["n_groups_expected"] = [float(USE[:, k].sum()) for k in range(K)]
def cm(x, P, w):
    x = np.asarray(x, float); return [float(np.sum(w * P[:, k] * x) / np.sum(w * P[:, k])) for k in range(P.shape[1])]
ch = {}
for kk, v in {1: "UB", 2: "Aimag centre", 3: "Soum centre", 4: "Countryside"}.items(): ch["loc_" + v] = cm(d4.location == kk, P, w4)
for qq in (1, 2, 3, 4): ch[f"Q{qq}"] = cm(d4.quarter == qq, P, w4)
ch["herder"] = cm(d4.herder, P, w4); ch["hhsize"] = cm(d4.n_members.fillna(d4.hhsize), P, w4)
ch["n_child_u15"] = cm(d4.n_child_u15.fillna(0), P, w4); ch["any60p"] = cm(d4.n_60p.fillna(0) > 0, P, w4)
ch["head_female"] = cm(d4.head_female.fillna(0), P, w4); ch["head_age"] = cm(d4.head_age.fillna(d4.head_age.median()), P, w4)
ch["food_stamp"] = cm(d4.food_stamp.fillna(0), P, w4)
R["w24"]["chars"] = ch
R["w24"]["chars_pop"] = {"herder": float(np.average(d4.herder, weights=w4)), "hhsize": float(np.average(d4.n_members.fillna(d4.hhsize), weights=w4)),
                         "n_child_u15": float(np.average(d4.n_child_u15.fillna(0), weights=w4)), "any60p": float(np.average(d4.n_60p.fillna(0) > 0, weights=w4)),
                         "head_female": float(np.average(d4.head_female.fillna(0), weights=w4)), "head_age": float(np.average(d4.head_age.fillna(d4.head_age.median()), weights=w4))}
R["w24"]["class_by_loc"] = {v: [blca.design_ratio(P[:, k] * (d4.location == kk).values, (d4.location == kk).values.astype(float), w4, st4, ps4) for k in range(K)]
                            for kk, v in {1: "UB", 2: "Aimag centre", 3: "Soum centre", 4: "Countryside"}.items()}
R["w24"]["class_by_q"] = {f"Q{qq}": [blca.design_ratio(P[:, k] * (d4.quarter == qq).values, (d4.quarter == qq).values.astype(float), w4, st4, ps4) for k in range(K)] for qq in (1, 2, 3, 4)}
fs = d4.food_stamp.fillna(0).values.astype(float)
R["w24"]["stamp_given_class"] = [blca.design_ratio(fs * P[:, k], P[:, k], w4, st4, ps4) for k in range(K)]
R["w24"]["class_given_stamp"] = [blca.design_ratio(P[:, k] * fs, fs, w4, st4, ps4) for k in range(K)]
R["w24"]["class_given_nostamp"] = [blca.design_ratio(P[:, k] * (1 - fs), 1 - fs, w4, st4, ps4) for k in range(K)]
# model fit
pi, th_a = wo["pi_adj"], wo["theta_adj"]; sel = np.linspace(0, len(pi) - 1, 400).astype(int)
mod = np.einsum("sk,sjkr->sjr", pi[sel], th_a[sel]); rows = []
for j in range(J):
    for r in range(4):
        m, se = blca.design_mean((X4[:, j] == r).astype(float), w4, st4, ps4); qq_ = mod[:, j, r]
        rows.append(dict(j=j, r=r, obs=m, lo=m - 1.96 * se, hi=m + 1.96 * se, mod=qq_.mean()))
mg = pd.DataFrame(rows); mg["in_ci"] = (mg["mod"] >= mg.lo) & (mg["mod"] <= mg.hi); mg.to_csv(B + "results/fit_marg.csv", index=False)
U = (X4 > 0).astype(float); wn = w4 / w4.sum(); obs_pair = (U * wn[:, None]).T @ U
pbar = pi[sel].mean(0); u = 1 - th_a[sel][:, :, :, 0].mean(0); mod_pair = (u * pbar[None, :]) @ u.T
marg = obs_pair.diagonal(); ind_pair = np.outer(marg, marg); iu = np.triu_indices(J, 1)
e_l = np.abs(mod_pair[iu] - obs_pair[iu]); e_i = np.abs(ind_pair[iu] - obs_pair[iu])
worst = np.argsort(-e_l)[:3]
R["w24"]["fit"] = dict(marg_n=len(mg), marg_in_ci=float(mg.in_ci.mean()), marg_meanabs=float((mg["mod"] - mg.obs).abs().mean()), marg_maxabs=float((mg["mod"] - mg.obs).abs().max()),
                        pair_n=int(len(iu[0])), pair_meanabs_lca=float(e_l.mean()), pair_meanabs_ind=float(e_i.mean()), pair_maxabs_lca=float(e_l.max()),
                        pair_within2_lca=float((e_l < .02).mean()), pair_within2_ind=float((e_i < .02).mean()),
                        worst=[(GN[iu[0][t]], GN[iu[1][t]], float(obs_pair[iu][t]), float(mod_pair[iu][t])) for t in worst])
np.savez(B + "results/fit_pair.npz", obs=obs_pair[iu], lca=mod_pair[iu], ind=ind_pair[iu])
# ------------------------------------------------------------------ WOLCA 2025 (replication)
w25 = pickle.load(open(B + "out/wolca2025.pkl", "rb")); K5 = w25["K"]; th25 = w25["theta"].mean(0)
cost = np.abs(th[:, :, None, :] - th25[:, None, :, :]).sum((0, 3)) / J
r_, c_ = linear_sum_assignment(cost); mp = {int(a): int(b) for a, b in zip(r_, c_)}
R["w25"] = dict(K=K5, K_dist=w25["K_adaptive_dist"], adj=w25["adj_info"], pi_adj=[q(w25["pi_adj"][:, k]) for k in range(K5)],
                map24to25=mp, cost=cost.tolist(), ess_pi=[ess2(w25["pi"][:, k]) for k in range(K5)])
EL25 = (th25 * np.arange(4)[None, None, :]).sum(-1); USE25 = 1 - th25[:, :, 0]
pd.DataFrame({"group": GN, **{f"use{k}": USE25[:, k] for k in range(K5)}, **{f"E{k}": EL25[:, k] for k in range(K5)}}).to_csv(B + "results/profiles2025.csv", index=False)
# second-best 2024 match for unmatched 2025 classes
R["w25"]["nearest24"] = {int(k): [int(np.argmin(cost[:, k])), float(cost[:, k].min())] for k in range(K5)}
# ------------------------------------------------------------------ projection with 2024 profiles held fixed
proj = {}
for yr, d, X, w, st, ps in ((2024, d4, X4, w4, st4, ps4), (2025, d5, X5, w5, st5, ps5)):
    for area, m in (("urban", d.location.isin([1, 2]).values), ("UB", (d.location == 1).values), ("rural", d.location.isin([3, 4]).values), ("all", np.ones(len(d), bool))):
        _, Pp = em_pi(th, X[m], w[m]); Pf = np.zeros((len(d), K)); Pf[m] = Pp; mm = m.astype(float)
        proj[f"{yr}_{area}"] = [blca.design_ratio(Pf[:, k] * mm, mm, w, st, ps) for k in range(K)]
        if area == "all":
            f_ = d.food_stamp.fillna(0).values.astype(float)
            proj[f"stamp_{yr}"] = [blca.design_ratio(f_ * Pf[:, k], Pf[:, k], w, st, ps) for k in range(K)]
R["proj"] = proj
# ------------------------------------------------------------------ rural/urban consumption change 2024 -> 2025
rows = []
for j, g in enumerate(G):
    r = {"group": GN[j]}
    for y, d in ((2024, d4), (2025, d5)):
        for a, m in (("rural", d.location.isin([3, 4])), ("urban", d.location.isin([1, 2]))):
            x = d[m]; r[f"{a}{y}"] = float(100 * np.average(x[g] > 0, weights=x.hhweight))
    rows.append(r)
ch_ = pd.DataFrame(rows); ch_["d_rural"] = ch_.rural2025 - ch_.rural2024; ch_["d_urban"] = ch_.urban2025 - ch_.urban2024
ch_.to_csv(B + "results/change_rural_urban.csv", index=False)
R["change"] = dict(mean_abs_rural=float(ch_.d_rural.abs().mean()), mean_abs_urban=float(ch_.d_urban.abs().mean()))
for y, d in ((2024, d4), (2025, d5)):
    for a, m in (("rural", d.location.isin([3, 4])), ("urban", d.location.isin([1, 2]))):
        x = d[m]; R["change"][f"ngroups_{a}{y}"] = float(np.average((x[G] > 0).sum(1), weights=x.hhweight))
json.dump(R, open(B + "results/stats.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print("ok")
