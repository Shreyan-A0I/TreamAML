"""Test the local LLM's venetoclax hypothesis: are PEAR1-high tumors monocytic-like, and does
that explain their venetoclax resistance?

Same Beat AML patients and model as fimm_pear1.py, with the published monocyte-like score
(van Galen cell type, Bottomly et al. 2022) added as one more covariate:

    z(resistance) ~ PEAR1 + LSC17 + age + not-at-diagnosis   [+ monocyte-like]

Run:  python -m src.validation.pear1_monocytic   ->  results/tables/pear1_monocytic.json
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.load import COLS, FILES, build_modeling_frame
from src.validation import fimm_pear1 as F

DRUGS = ("Venetoclax", "Trametinib", "Panobinostat")
CELL_TYPES = ["HSC-like", "Progenitor-like", "GMP-like", "Promono-like", "Monocyte-like", "cDC-like"]

# %% Beat AML: expression, drug response and covariates for the same 430 patients as fimm_pear1.py
f = build_modeling_frame(verbose=False)
meta = f["meta"]
beat = F.load_beat()
X, auc, cov = beat["X"], beat["auc"], beat["cov"]
# LSC17 on the genes present in BOTH cohorts, exactly as fimm_pear1.py does (16 of 17 genes)
fimm_dir = Path(os.environ.get("FIMM_DIR", F.ROOT.parent / "Functional_Precision_Medicine_Tumor_Board_AML"))
fimm_genes = set(pd.read_csv(fimm_dir / "File_7_RNA_seq_CPM_163S_4Healthy.csv", usecols=[0]).iloc[:, 0])
lsc = {}
for sym, w in F.LSC17.items():
    for name in [sym] + F.ALIASES.get(sym, []):
        gid = beat["label_to_id"].get(name)
        if gid and gid in X.columns and gid in fimm_genes:
            lsc[gid] = w
            break
print("LSC17 genes used:", len(lsc))
cov = F.add_scores(cov, X, lsc)

# published cell-type scores, matched by RNA sample
vg = pd.read_excel(FILES["vg_scores"]).set_index("dbgap_rnaseq_sample")
ct = vg.reindex(meta[COLS["rna_id"]].to_numpy())
ct.index = cov.index
for c in CELL_TYPES:
    cov[c] = F.zscore(ct[c]).to_numpy()
print("patients with a monocyte-like score:", int(cov["Monocyte-like"].notna().sum()), "of", len(cov))

# %% 1) does PEAR1 track maturation state?
corr = {}
for c in CELL_TYPES:
    ok = cov[["pear1", c]].notna().all(axis=1)
    rho, p = stats.spearmanr(cov.loc[ok, "pear1"], cov.loc[ok, c])
    corr[c] = {"n": int(ok.sum()), "spearman": float(rho), "p": float(p)}
    print(f"PEAR1 vs {c:15s} rho={rho:+.2f}  p={p:.2g}  n={ok.sum()}")

# %% 2) does adding the monocyte-like score remove the PEAR1 drug effects?
key = {F.drug_key(c): c for c in auc.columns}
base = ["lsc", "age", "nondx"]
out = {}
for d in DRUGS:
    col = key[F.drug_key(d)]
    ok = auc[col].notna() & cov[["pear1", "Monocyte-like"] + base].notna().all(axis=1)
    y = F.zscore(auc.loc[ok, col]).to_numpy()
    p1 = cov.loc[ok, "pear1"].to_numpy()
    rest = [cov.loc[ok, c].to_numpy() for c in base]
    mono = cov.loc[ok, "Monocyte-like"].to_numpy()
    b0, se0, pv0 = F.ols_effect(y, [p1] + rest)
    b1, se1, pv1 = F.ols_effect(y, [p1] + rest + [mono])
    bm, sem, pvm = F.ols_effect(y, [mono, p1] + rest)
    out[d] = {"n": int(ok.sum()),
              "pear1_without_mono": {"beta": b0, "se": se0, "p": pv0},
              "pear1_with_mono": {"beta": b1, "se": se1, "p": pv1},
              "mono_with_pear1": {"beta": bm, "se": sem, "p": pvm}}
    print(f"{d:13s} n={ok.sum():3d}  PEAR1 {b0:+.2f} (p={pv0:.2g}) -> {b1:+.2f} (p={pv1:.2g}) with monocyte-like; "
          f"monocyte-like {bm:+.2f} (p={pvm:.2g})")

# %% save
res = {"model": "z(resistance) ~ PEAR1 + LSC17 + age + not-at-diagnosis [+ monocyte-like], Beat AML",
       "pear1_vs_cell_types": corr, "drugs": out}
path = F.TABLES / "pear1_monocytic.json"
path.write_text(json.dumps(res, indent=2))
print("wrote", path)
