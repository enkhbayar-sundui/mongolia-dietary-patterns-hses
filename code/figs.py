import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#8a8984", "axes.labelcolor": "#3d3c39",
                     "xtick.color": "#3d3c39", "ytick.color": "#3d3c39", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import B
O = B + "results/"; F = B + "paper/fig/"
R = json.load(open(O + "stats.json")); w = R["w24"]; K = w["K"]
NAMES = ["P1 Mixed staples", "P2 Traditional pastoral", "P3 Diverse urban", "P4 Limited variety", "P5 Diverse, high quantity"]
SH = ["P1", "P2", "P3", "P4", "P5"]
PAL = ["#2a78d6", "#eb6834", "#1e9e6a", "#c8318a", "#7a4fd0"]
pi = [100 * w["pi_adj"][k][0] for k in range(K)]
# ---- Fig 1 heatmap
p = pd.read_csv(O + "profiles2024.csv"); EL = p[[f"E{k}" for k in range(K)]].values
cm = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#b7d3f2", "#5b9be3", "#1f5fae", "#0d3a73"])
fig, ax = plt.subplots(figsize=(5.6, 7.4))
im = ax.imshow(EL, aspect="auto", cmap=cm, vmin=0, vmax=3)
for j in range(EL.shape[0]):
    for k in range(K):
        ax.text(k, j, f"{EL[j,k]:.1f}", ha="center", va="center", fontsize=6.6, color="white" if EL[j, k] > 1.7 else "#1f1f1e")
ax.set_yticks(range(len(p))); ax.set_yticklabels(p.group, fontsize=7.2)
ax.set_xticks(range(K)); ax.set_xticklabels([f"{SH[k]}\n{pi[k]:.1f}%" for k in range(K)], fontsize=7.4)
ax.xaxis.tick_top(); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[0, 1, 2, 3]); cb.outline.set_visible(False)
cb.ax.set_yticklabels(["0 none", "1 low", "2 medium", "3 high"], fontsize=7)
fig.tight_layout(); fig.savefig(F + "fig1_profiles2024.pdf"); fig.savefig(F + "fig1_profiles2024.png", dpi=200); plt.close(fig)
# ---- Fig 2 composition by location (100% stacked horizontal bars)
locs = ["UB", "Aimag centre", "Soum centre", "Countryside"]; lab = ["Ulaanbaatar", "Aimag centres", "Soum centres", "Countryside"]
fig, ax = plt.subplots(figsize=(6.4, 2.4))
for i, L in enumerate(locs):
    left = 0
    for k in range(K):
        v = 100 * w["class_by_loc"][L][k][0]
        ax.barh(i, v, left=left, color=PAL[k], edgecolor="white", linewidth=1.2, height=0.62)
        if v >= 6: ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white")
        left += v
ax.set_yticks(range(4)); ax.set_yticklabels(lab); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of households (%)")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
hs = [plt.Rectangle((0, 0), 1, 1, color=PAL[k]) for k in range(K)]
ax.legend(hs, NAMES, ncol=3, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, 1.42))
fig.tight_layout(); fig.savefig(F + "fig2_location.pdf"); fig.savefig(F + "fig2_location.png", dpi=200); plt.close(fig)
# ---- Fig 3 urban shares 2024 vs 2025 (2024 profiles)
pr = R["proj"]
fig, ax = plt.subplots(figsize=(6.0, 2.6)); x = np.arange(K); dx = 0.17
for yr, off, col in (("2024", -dx, "#8a8984"), ("2025", dx, "#2a78d6")):
    m = np.array([100 * a for a, b in pr[f"{yr}_urban"]]); se = np.array([100 * b for a, b in pr[f"{yr}_urban"]])
    ax.errorbar(x + off, m, yerr=1.96 * se, fmt="o", ms=5, color=col, ecolor=col, elinewidth=1.4, capsize=0, label=yr, mec="white", mew=0.6)
    for xi, mi in zip(x + off, m): ax.text(xi + (0.06 if off > 0 else -0.06), mi, f"{mi:.1f}", fontsize=6.6, va="center", ha="left" if off > 0 else "right", color="#3d3c39")
ax.set_xticks(x); ax.set_xticklabels([n.replace(" ", "\n", 1) for n in NAMES], fontsize=7.2); ax.set_ylabel("Share of urban households (%)")
ax.set_ylim(0, 42); ax.grid(axis="y", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig(F + "fig3_urban_change.pdf"); fig.savefig(F + "fig3_urban_change.png", dpi=200); plt.close(fig)
# ---- Fig 4 model fit
mg = pd.read_csv(O + "fit_marg.csv"); pp = np.load(O + "fit_pair.npz")
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0))
ax[0].plot([0, 1], [0, 1], color="#8a8984", lw=0.8, ls="--")
ax[0].errorbar(mg.obs, mg["mod"], xerr=(mg.hi - mg.obs), fmt="o", ms=2.8, color="#2a78d6", ecolor="#b7d3f2", elinewidth=1, mec="white", mew=0.3)
ax[0].set_xlabel("Observed (design-weighted)"); ax[0].set_ylabel("Model-implied"); ax[0].set_title("(a) Food group × level (116 cells)", fontsize=8)
ax[1].plot([0, 1], [0, 1], color="#8a8984", lw=0.8, ls="--")
ax[1].plot(pp["obs"], pp["ind"], "o", ms=2.3, color="#eb6834", alpha=0.6, label="Independence")
ax[1].plot(pp["obs"], pp["lca"], "o", ms=2.3, color="#2a78d6", alpha=0.85, label="WOLCA (K = 5)")
ax[1].set_xlabel("Observed co-consumption"); ax[1].set_title("(b) Pairs of food groups (406 pairs)", fontsize=8)
ax[1].legend(frameon=False, fontsize=7, loc="upper left")
for a in ax: a.grid(color="#e6e5e0", lw=0.6); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(F + "fig4_fit.pdf"); fig.savefig(F + "fig4_fit.png", dpi=200); plt.close(fig)
# ---- Fig A1 2025 profiles
p5 = pd.read_csv(O + "profiles2025.csv"); K5 = R["w25"]["K"]; EL5 = p5[[f"E{k}" for k in range(K5)]].values
inv = {v: int(k) for k, v in R["w25"]["map24to25"].items()}
labs = []
for k in range(K5):
    pk = 100 * R["w25"]["pi_adj"][k][0]
    labs.append(f"{SH[inv[k]]}\n{pk:.1f}%" if k in inv else f"New\n{pk:.1f}%")
fig, ax = plt.subplots(figsize=(6.4, 7.4)); im = ax.imshow(EL5, aspect="auto", cmap=cm, vmin=0, vmax=3)
for j in range(EL5.shape[0]):
    for k in range(K5): ax.text(k, j, f"{EL5[j,k]:.1f}", ha="center", va="center", fontsize=6.4, color="white" if EL5[j, k] > 1.7 else "#1f1f1e")
ax.set_yticks(range(len(p5))); ax.set_yticklabels(p5.group, fontsize=7.2); ax.set_xticks(range(K5)); ax.set_xticklabels(labs, fontsize=7.2)
ax.xaxis.tick_top(); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[0, 1, 2, 3]); cb.outline.set_visible(False); cb.ax.set_yticklabels(["0 none", "1 low", "2 medium", "3 high"], fontsize=7)
fig.tight_layout(); fig.savefig(F + "figA1_profiles2025.pdf"); fig.savefig(F + "figA1_profiles2025.png", dpi=200); plt.close(fig)
print("figs ok", labs)
