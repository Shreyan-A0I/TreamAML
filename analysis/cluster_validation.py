"""Are the patient groups real? Several clustering methods, judged against biology they never saw.

    python -m analysis.cluster_validation

All methods cluster the same input: the six cell-type scores (z-scored). Each grouping is then
scored on anchors fixed in advance from the literature:
  FAB      pathologist morphology: M0/M1 primitive, M2/M3 granulocytic, M4/M5 monocytic (Cramer's V)
  genetics NPM1 and KMT2A fusions -> monocytic; CEBPA biallelic, RUNX1, TP53 -> primitive;
           PML-RARA, RUNX1-RUNX1T1 -> granulocytic (mean Cramer's V over the 7 markers)
  veneto   monocytic AML resists venetoclax (Pei 2020, Kuusanmaki 2020): share of venetoclax
           variance explained by the groups (eta^2 on ranks), Beat AML and FIMM
  stable   mean ARI when refit on 80% subsamples
Baseline: cut the first principal component (the maturation axis) into k equal slices.
If a method cannot beat the slices, discrete groups add nothing over one continuous score.

Output: results/tables/cluster_validation.csv
"""
from __future__ import annotations

import xgboost  # noqa: F401  (import before sklearn: avoids an OpenMP clash)

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from analysis.common import RESULTS, load_frame

FAB = {"M0": "primitive", "M1": "primitive", "M2": "granulocytic", "M3": "granulocytic",
       "M4": "monocytic", "M4eo": "monocytic", "M5": "monocytic", "M5a": "monocytic"}
VEN = "Venetoclax"


def cramers_v(a, b):
    t = pd.crosstab(a, b)
    if t.shape[0] < 2 or t.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    return np.sqrt(chi2 / (t.to_numpy().sum() * (min(t.shape) - 1)))


def eta2_ranks(lab, y):
    """Kruskal-Wallis H turned into variance explained (0 = groups identical)."""
    ok = y.notna().to_numpy()
    lab, y = np.asarray(lab)[ok], y[ok]
    groups = [y[lab == c] for c in np.unique(lab) if (lab == c).sum() >= 5]
    if len(groups) < 2:
        return np.nan, np.nan
    h, p = stats.kruskal(*groups)
    return max(h - len(groups) + 1, 0) / (len(y) - len(groups)), p


def anchors(F):
    """Biology labels the clustering never sees."""
    meta = F["meta"]
    fab = meta.fabBlastMorphology.str.strip().map(FAB)
    fus = meta.consensusAMLFusions.fillna("")
    mut = F["muts"].reindex(meta.index)
    gen = pd.DataFrame({
        "NPM1": mut["NPM1"], "KMT2A": fus.str.contains("KMT2A").astype(float),
        "CEBPA_bi": meta.CEBPA_Biallelic.eq("bi").astype(float), "RUNX1": mut["RUNX1"],
        "TP53": mut["TP53"], "PML-RARA": fus.eq("PML-RARA").astype(float),
        "RUNX1-RUNX1T1": fus.eq("RUNX1-RUNX1T1").astype(float)}, index=meta.index)
    z = (F["auc"] - F["auc"].mean()) / F["auc"].std()
    return fab, gen, z[VEN]


def fimm_inputs():
    """FIMM cell-type scores (z-scored within FIMM, same column order) and venetoclax z."""
    from analysis.fimm import fimm_expression, fimm_samples, fimm_targets, shared_scores
    f = fimm_samples()
    _, sc = shared_scores(fimm_expression(f["rna"]))
    S = sc.filter(like="ct.").rename(columns=lambda c: c[3:])
    return (S - S.mean()) / S.std(), fimm_targets(f, [VEN])[VEN]


def stability(fit, X, lab, rng, n=30):
    aris = []
    for _ in range(n):
        i = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        aris.append(adjusted_rand_score(lab[i], fit(X[i])))
    return np.mean(aris)


def methods(k):
    """name -> function(X) returning labels. All see only the six scores."""
    pc1 = lambda X: PCA(1).fit_transform(X)[:, 0]
    return {
        "PC1 slices (baseline)": lambda X: pd.qcut(pc1(X), k, labels=False),
        "k-means": lambda X: KMeans(k, n_init=20, random_state=0).fit_predict(X),
        "Gaussian mixture": lambda X: GaussianMixture(k, n_init=5, random_state=0).fit_predict(X),
        "Ward hierarchical": lambda X: AgglomerativeClustering(k, linkage="ward").fit_predict(X),
        "spectral (kNN graph)": lambda X: SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=15,
                                                             random_state=0).fit_predict(X),
    }


def main():
    F = load_frame()
    meta = F["meta"]
    S = F["states"].loc[meta.index]
    mu, sd = S.mean(), S.std()
    X = ((S - mu) / sd).to_numpy()
    fab, gen, ven = anchors(F)
    Sf, ven_f = fimm_inputs()
    Xf = Sf[S.columns].to_numpy()
    rng = np.random.default_rng(0)

    # step 1: does any method choose its own number of groups?
    bic = {g: GaussianMixture(g, n_init=5, random_state=0).fit(X).bic(X) for g in range(1, 8)}
    hd = HDBSCAN(min_cluster_size=20).fit_predict(X)
    print("Gaussian mixture BIC by k:", {g: round(b) for g, b in bic.items()}, "-> best k =", min(bic, key=bic.get))
    print(f"HDBSCAN (density): {len(set(hd) - {-1})} groups, {np.mean(hd == -1):.0%} of patients left as noise")

    # step 2: every method x k, scored on the anchors
    rows = []
    for k in (2, 3, 4):
        for name, fit in methods(k).items():
            lab = np.asarray(fit(X))
            e_b, p_b = eta2_ranks(lab, ven)
            row = {"k": k, "method": name, "sizes": sorted(np.bincount(lab).tolist()),
                   "stability": stability(fit, X, lab, rng),
                   "FAB_V": cramers_v(lab[fab.notna().to_numpy()], fab.dropna()),
                   "genetics_V": np.nanmean([cramers_v(lab[gen[c].notna().to_numpy()], gen[c].dropna()) for c in gen]),
                   "venetoclax_eta2_beat": e_b, "venetoclax_p_beat": p_b}
            # step 3: carry the Beat AML grouping to FIMM (nearest centroid, no refitting)
            cent = np.vstack([X[lab == c].mean(0) for c in range(k)])
            lab_f = np.argmin(((Xf[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
            row["venetoclax_eta2_fimm"], row["venetoclax_p_fimm"] = eta2_ranks(lab_f, ven_f.reindex(Sf.index))
            rows.append(row)
            print({c: (round(v, 3) if isinstance(v, float) else v) for c, v in row.items()}, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "cluster_validation.csv", index=False)
    print(out.round(3).to_string(index=False))

    # step 4: what the k = 3 k-means groups look like on the anchors
    lab = KMeans(3, n_init=50, random_state=0).fit_predict(X)
    prof = S.groupby(lab).mean()
    name = {prof["Monocyte-like"].idxmax(): "monocytic", prof["HSC-like"].idxmax(): "primitive"}
    name[({0, 1, 2} - set(name)).pop()] = "GMP-like"
    g = pd.Series(lab, index=meta.index).map(name)
    print("\nFAB morphology by k-means group (row %):")
    print((pd.crosstab(g, fab, normalize="index") * 100).round(0).to_string())
    print("\nmutation / fusion rate by group (%):")
    print((gen.groupby(g).mean() * 100).round(0).to_string())
    print("\nvenetoclax z by group (lower = more sensitive):")
    print(ven.groupby(g).agg(["mean", "count"]).round(2).to_string())


if __name__ == "__main__":
    main()
