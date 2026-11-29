"""Slide-ready version of the FIMM replication scatter: big text, three labeled drugs, the rest faded.

    python -m src.validation.slide_figure        # needs results/tables/fimm_pear1_drugs.csv

Writes results/figures/fimm_pear1_slide.png (light background).
"""
# %%
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
t = pd.read_csv(ROOT / "results" / "tables" / "fimm_pear1_drugs.csv").dropna(subset=["beta_beat", "beta_fimm"])

NAVY, GREY, FADE, TINT = "#24324A", "#5B6573", "#C9D1DB", "#E8F0FB"
HEAD = {"venetoclax": ("Venetoclax", "#1F9D6B", "o"),    # green  = replicates
        "trametinib": ("Trametinib", "#E08A1E", "^"),    # amber  = borderline
        "panobinostat": ("Panobinostat", "#5B6573", "X")}  # slate  = did not replicate
# label position: (dx, dy) in points from the dot, or a data-coordinate spot with a leader line
OFFSET = {"venetoclax": ("pts", -16, 16, "right"), "trametinib": ("pts", -16, -24, "right"), "panobinostat": ("data", -0.50, 0.30, "left")}

# %%  one plot
lim = float(max(t["beta_beat"].abs().max(), t["beta_fimm"].abs().max())) + 0.10
fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=220)
ax.fill_between([0, lim], 0, lim, color=TINT, zorder=0)       # same direction in both cohorts
ax.fill_between([-lim, 0], -lim, 0, color=TINT, zorder=0)
ax.axhline(0, color=GREY, lw=1.0, zorder=1)
ax.axvline(0, color=GREY, lw=1.0, zorder=1)

key = t["drug_fimm"].str.lower()
rest = ~key.isin(HEAD)
ax.scatter(t.loc[rest, "beta_beat"], t.loc[rest, "beta_fimm"], s=46, color=FADE, edgecolor="white", lw=0.8, zorder=2)
for k, (name, col, mk) in HEAD.items():
    r = t[key == k]
    if r.empty:
        continue
    x, y = float(r["beta_beat"].iloc[0]), float(r["beta_fimm"].iloc[0])
    ax.scatter([x], [y], s=260, color=col, marker=mk, edgecolor="white", lw=1.6, zorder=4)
    mode, a, b, ha = OFFSET[k]
    arrow = dict(arrowstyle="-", color=GREY, lw=1.2, shrinkA=4, shrinkB=9)
    kw = dict(ha=ha, va="center", fontsize=17, fontweight="bold", color=NAVY, zorder=5)
    if mode == "pts":
        ax.annotate(name, (x, y), xytext=(a, b), textcoords="offset points", **kw)
    else:
        ax.annotate(name, (x, y), xytext=(a, b), textcoords="data", arrowprops=arrow, **kw)

ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_aspect("equal")
ax.set_title("Shaded = same direction in both cohorts", loc="left", fontsize=12, color=GREY, style="italic", pad=8)
ax.set_xlabel("Effect in Beat AML\n← PEAR1-high more sensitive          PEAR1-high more resistant →", fontsize=13, color=NAVY, labelpad=10)
ax.set_ylabel("Effect in FIMM\n← more sensitive          more resistant →", fontsize=13, color=NAVY, labelpad=10)
ax.tick_params(labelsize=12, colors=GREY)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(FADE)
fig.tight_layout()
out = ROOT / "results" / "figures" / "fimm_pear1_slide.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
