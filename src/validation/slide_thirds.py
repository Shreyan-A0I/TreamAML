"""Plain-language view of the PEAR1 effect: split patients into the lowest and highest third of PEAR1 and ask
how many in each group have cells MORE RESISTANT THAN THE TYPICAL PATIENT (resistance above the cohort median).
50% would mean PEAR1 makes no difference.

    python -m src.validation.slide_thirds        # needs the Beat AML data and the FIMM folder (FIMM_DIR)

Writes results/tables/fimm_pear1_thirds.csv and two light-background slide figures in results/figures.
"""
# %% compute
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.validation import fimm_pear1 as F

ROOT = Path(__file__).resolve().parents[2]
FIMM = Path(os.environ.get("FIMM_DIR", ROOT.parent / "Functional_Precision_Medicine_Tumor_Board_AML"))
DRUGS = ("Venetoclax", "Trametinib", "Panobinostat")


def lsc_ids(beat, fimm) -> dict:
    ids = {}
    for sym, w in F.LSC17.items():
        for name in [sym] + F.ALIASES.get(sym, []):
            g = beat["label_to_id"].get(name)
            if g and g in beat["X"].columns and g in fimm["rna"].index:
                ids[g] = w
                break
    return ids


def thirds(cov: pd.DataFrame, y: pd.Series, adjust: list[str]) -> dict:
    """Same patients as the regression: those with the drug measured and every covariate present."""
    ok = y.notna() & cov[["pear1"] + adjust].notna().all(axis=1)
    y, c = y[ok], cov.loc[ok]
    above = (y.rank(pct=True) > 0.5).to_numpy()
    lo = (c["pear1"] <= c["pear1"].quantile(1 / 3)).to_numpy()
    hi = (c["pear1"] >= c["pear1"].quantile(2 / 3)).to_numpy()
    return {"n": int(ok.sum()), "n_low": int(lo.sum()), "n_high": int(hi.sum()),
            "share_low": 100 * above[lo].mean(), "share_high": 100 * above[hi].mean()}


def column(df: pd.DataFrame, name: str) -> str:
    return next(c for c in df.columns if F.drug_key(c) == F.drug_key(name))


beat, fimm = F.load_beat(), F.load_fimm(FIMM)
ids = lsc_ids(beat, fimm)
cohorts = {"Beat AML": (F.add_scores(beat["cov"], beat["X"], ids), beat["auc"], ["lsc", "age", "nondx"]),
           "FIMM": (F.add_scores(fimm["cov"], fimm["rna"].T, ids), fimm["resp"], ["lsc", "age", "nondx", "cm"])}
rows = [{"cohort": c, "drug": d, **thirds(cov, resp[column(resp, d)], adj)}
        for c, (cov, resp, adj) in cohorts.items() for d in DRUGS]
table = pd.DataFrame(rows)
out_t = ROOT / "results" / "tables" / "fimm_pear1_thirds.csv"
out_t.parent.mkdir(parents=True, exist_ok=True)
table.round(1).to_csv(out_t, index=False)
print(table.round(1).to_string(index=False))

# %% plotting helpers
NAVY, GREY, FADE, LOW = "#24324A", "#5B6573", "#C9D1DB", "#AFC0D3"
COLOR = {"Venetoclax": "#1F9D6B", "Trametinib": "#E08A1E", "Panobinostat": "#5B6573"}
MARK = {"Venetoclax": "✓", "Trametinib": "~", "Panobinostat": "✗"}
FIG_DIR = ROOT / "results" / "figures"
SP = 1.45   # spacing between the two cohort groups (leaves room for the reference label)


def draw(ax, drug: str, first: bool, size: int = 17) -> None:
    sub = table[table["drug"] == drug].set_index("cohort").loc[["Beat AML", "FIMM"]]
    xs = []
    for i, (cohort, r) in enumerate(sub.iterrows()):
        for off, key, col in ((-0.21, "share_low", LOW), (0.21, "share_high", COLOR[drug])):
            x = i * SP + off
            ax.bar(x, r[key], width=0.38, color=col, zorder=3)
            ax.text(x, r[key] + 2, f"{r[key]:.0f}%", ha="center", va="bottom", fontsize=size, fontweight="bold", color=NAVY,
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9))
            xs.append((x, "Low" if off < 0 else "High"))
        ax.text(i * SP, -0.2, cohort, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=size - 2,
                fontweight="bold", color=NAVY)
        ax.text(i * SP, -0.3, f"{int(r['n_low'])} / {int(r['n_high'])} patients", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=size - 7, color=GREY)
    ax.set_xticks([x for x, _ in xs])
    ax.set_xticklabels([l for _, l in xs], fontsize=size - 4, color=GREY)
    ax.tick_params(axis="x", length=0)
    ax.axhline(50, color=GREY, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.6, SP + 0.6)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)], fontsize=size - 5, color=GREY)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(FADE)
    if first:
        ax.set_ylabel("% with cells more resistant\nthan the typical patient", fontsize=size - 4, color=NAVY, labelpad=8)


# %% figure 1: venetoclax only (for the card)
fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=220)
draw(ax, "Venetoclax", first=True)
ax.text(SP / 2, 51.5, "no PEAR1\neffect = 50%", ha="center", va="bottom", fontsize=11, color=GREY, style="italic", linespacing=1.1)
ax.set_title("Patients with low vs high PEAR1 (lowest vs highest third)", loc="left", fontsize=13, color=GREY, pad=10)
fig.subplots_adjust(left=0.17, right=0.98, top=0.88, bottom=0.28)
p1 = FIG_DIR / "fimm_pear1_venetoclax_thirds.png"
fig.savefig(p1, facecolor="white")
plt.close(fig)
print("wrote", p1)

# %% figure 2: all three drugs
fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), dpi=200, sharey=True)
for k, (ax, d) in enumerate(zip(axes, DRUGS)):
    draw(ax, d, first=(k == 0), size=15)
    ax.set_title(f"{d}  {MARK[d]}", fontsize=20, fontweight="bold", color=COLOR[d], pad=12)
axes[0].text(SP / 2, 51.5, "no PEAR1\neffect = 50%", ha="center", va="bottom", fontsize=10, color=GREY, style="italic", linespacing=1.1)
fig.suptitle("Low vs high PEAR1 (lowest vs highest third of patients)", x=0.08, ha="left", fontsize=14, color=GREY, y=0.975)
fig.subplots_adjust(left=0.08, right=0.99, top=0.82, bottom=0.27, wspace=0.12)
p2 = FIG_DIR / "fimm_pear1_thirds_all_drugs.png"
fig.savefig(p2, facecolor="white")
plt.close(fig)
print("wrote", p2)
