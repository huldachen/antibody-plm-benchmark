#!/usr/bin/env python3
"""
E4b + tier-3 CI + inflation factor — full-CDR corrections (plm env).

(A) AntiFold full-CDR (results/absci_antifold_fullcdr.csv): improver enrichment
    and partial correlation controlling for FULL-CDR mutation count (the earlier
    partial-corr controlled HCDR3 count only). Does "AntiFold = counter" hold?
(B) Tier-3 CI: strict Recall@100 on the full-CDR d>=3 distance split, with 95%
    CIs — is the Ridge-vs-MutCount gap within noise (demote tier 3)?
(C) Inflation factor: the corrected leaky-vs-leakage-free ratio (ρ d=1 vs d>=5).

Run (plm env): python experiments/e4b_fullcdr_eval.py
Output: results/absci_e4b_fullcdr.csv, stdout.
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from evaluation.paths import result_path  # noqa: E402
from evaluation.metrics import partial_spearman  # noqa: E402
from evaluation.cdr import (  # noqa: E402
    ABSCI_WT_CDRS, CDR_COLUMNS, assert_row_aligned, full_cdr_mutation_count,
)

from experiments.absci_fewshot_common import one_hot, ridge_scorer, SCORED_CSV  # noqa: E402
from evaluation.improver_metrics import (  # noqa: E402
    improver_mask, near_improver_mask, beat_parent_enrichment,
)
from evaluation.lowN_protocol import run_learning_curve_fixed, summarize  # noqa: E402

FULLCDR = result_path("absci_antifold_fullcdr.csv")
CRYSTAL = result_path("absci_antifold_crystal.csv")
OUT_CSV = result_path("absci_e4b_fullcdr.csv")
CDRS = list(CDR_COLUMNS)
WT = ABSCI_WT_CDRS




def main() -> None:
    df = pd.read_csv(SCORED_CSV)
    # Positional joins, deliberately: HCDR3 is not a unique key in this pool
    # (17 values repeat over 43 rows), so merge(on="HCDR3") fans rows out
    # instead of aligning them. Both AntiFold files were written in
    # absci_all_scored order -- asserted, not assumed.
    af_full, af_cryst = pd.read_csv(FULLCDR), pd.read_csv(CRYSTAL)
    assert_row_aligned(df, af_full, what="antifold_fullcdr")
    assert_row_aligned(df, af_cryst, what="antifold_crystal")
    df["antifold_fullcdr"] = af_full["antifold_fullcdr_score"].values
    df["antifold_crystal"] = af_cryst["antifold_crystal_score"].values
    fit = df["neg_log_Kd"].values
    parent = float(df.loc[df["NumMutations"] == 0, "neg_log_Kd"].iloc[0])
    strict, near = improver_mask(fit, parent), near_improver_mask(fit, 0.10)
    records = []  # tidy rows -> OUT_CSV (so every reported number has a committed artifact)

    # Full-CDR mutation count = total CDR Hamming from WT (29-position basis).
    # NOT df["NumMutations"], which is HCDR3-only -- see evaluation/cdr.py.
    full_mut = full_cdr_mutation_count(df)
    df["MutCount_full"] = -full_mut
    h3_full_corr = spearmanr(df['NumMutations'], full_mut)[0]
    records.append({"section": "count_corr", "metric": "spearman_HCDR3_vs_fullCDR_mutcount",
                    "model": "", "tier": "", "N": "", "value": h3_full_corr})
    print(f"HCDR3 count vs full-CDR count: corr={h3_full_corr:.3f}\n")

    # (A) AntiFold full-CDR enrichment vs HCDR3-only + baselines.
    print("(A) Enrichment (MW p) — near tier / strict tier:")
    for name, col in [("AntiFold-crystal(HCDR3)", "antifold_crystal"),
                      ("AntiFold-fullCDR", "antifold_fullcdr"),
                      ("MutCount(HCDR3)", None), ("MutCount(fullCDR)", "MutCount_full"),
                      ("BLOSUM62", "BLOSUM62_score")]:
        s = -df["NumMutations"].values if col is None else df[col].values
        en = beat_parent_enrichment(s, fit, parent, positive_mask=near)["MW_p_enrich"]
        es = beat_parent_enrichment(s, fit, parent, positive_mask=strict)["MW_p_enrich"]
        records.append({"section": "enrichment", "metric": "MW_p_enrich",
                        "model": name, "tier": "near", "N": "", "value": en})
        records.append({"section": "enrichment", "metric": "MW_p_enrich",
                        "model": name, "tier": "strict", "N": "", "value": es})
        print(f"  {name:<24} near={en:.2e}  strict={es:.3f}")

    # (A) partial correlation among binders, control = HCDR3 count vs full count.
    b = df[df["neg_log_Kd"].notna()]
    fitb = b["neg_log_Kd"].values
    print("\n(A) AntiFold-fullCDR partial correlation (binders, n=%d):" % len(b))
    raw = spearmanr(b["antifold_fullcdr"], fitb)
    p_h3 = partial_spearman(b["antifold_fullcdr"].values, fitb, b["NumMutations"].values)
    p_full = partial_spearman(b["antifold_fullcdr"].values, fitb,
                              full_mut[df["neg_log_Kd"].notna().values])
    rho_vs_mut = spearmanr(b['antifold_fullcdr'],
                           full_mut[df['neg_log_Kd'].notna().values])[0]
    for k, v in [("antifold_fullcdr_raw_rho", raw[0]),
                 ("antifold_fullcdr_raw_p", raw[1]),
                 ("antifold_fullcdr_partial_rho_ctrl_HCDR3", p_h3[0]),
                 ("antifold_fullcdr_partial_p_ctrl_HCDR3", p_h3[1]),
                 ("antifold_fullcdr_partial_rho_ctrl_fullCDR", p_full[0]),
                 ("antifold_fullcdr_partial_p_ctrl_fullCDR", p_full[1]),
                 ("antifold_fullcdr_rho_vs_fullCDR_mutcount", rho_vs_mut)]:
        records.append({"section": "partial_corr", "metric": k,
                        "model": "AntiFold-fullCDR", "tier": "binders",
                        "N": len(b), "value": v})
    print(f"  raw rho={raw[0]:+.3f} (p={raw[1]:.3f}); "
          f"partial|HCDR3count={p_h3[0]:+.3f} (p={p_h3[1]:.3f}); "
          f"partial|fullCDRcount={p_full[0]:+.3f} (p={p_full[1]:.3f})")
    print(f"  rho(AntiFold-fullCDR, fullCDR mutcount)={rho_vs_mut:+.3f}")

    # (B) tier-3 CI: full-CDR d>=3 split, strict Recall@100 with CIs.
    Xs = [one_hot(df[c].values) for c in CDRS]
    X_full = np.hstack(Xs)
    L_full = sum(len(df[c].iloc[0]) for c in CDRS)
    D = (L_full - (X_full @ X_full.T)).astype(int)
    n = len(df)
    n_comp, labels = connected_components(csr_matrix((D <= 2).astype(int)),
                                          directed=False)  # d_link=2 -> d>=3
    ev = set(labels[np.where(strict)[0]].tolist())
    cnt = sum((labels == c).sum() for c in ev)
    rng = np.random.default_rng(0)
    others = [c for c in range(n_comp) if c not in ev]
    rng.shuffle(others)
    for c in others:
        if cnt >= int(0.40 * n):
            break
        ev.add(c)
        cnt += (labels == c).sum()
    eval_idx = np.sort(np.where(np.isin(labels, list(ev)))[0])
    pool_idx = np.sort(np.where(~np.isin(labels, list(ev)))[0])
    binder = (df["Binder"].values == 1).astype(int)
    y = np.where(np.isfinite(fit), fit, float(np.nanmin(fit)) - 1.0)
    scorers = {"Ridge(full-CDR)": ridge_scorer(X_full, y),
               "MutCount": lambda tr, te, s: df["NumMutations"].values[te] * -1.0}
    curve = run_learning_curve_fixed(scorers, fit, binder, parent, strict, near,
                                     pool_idx, eval_idx, (50, 100, 500), n_seeds=20)
    print("\n(B) Tier-3 CI — full-CDR d>=3, strict Recall@100 (mean +/- 95%CI):")
    s = summarize(curve, "strict_Recall@100")
    for N in (50, 100, 500):
        r = s[(s.method == "Ridge(full-CDR)") & (s.N == N)].iloc[0]
        m = s[(s.method == "MutCount") & (s.N == N)].iloc[0]
        gap = r["mean"] - m["mean"]
        gap_ci = np.hypot(r["ci"], m["ci"])
        verdict = "straddles 0" if abs(gap) < gap_ci else "gap outside CI"
        for meth, row in [("Ridge(full-CDR)", r), ("MutCount", m)]:
            records.append({"section": "tier3_ci", "metric": "strict_Recall@100_mean",
                            "model": meth, "tier": "d>=3", "N": N, "value": row["mean"]})
            records.append({"section": "tier3_ci", "metric": "strict_Recall@100_ci95",
                            "model": meth, "tier": "d>=3", "N": N, "value": row["ci"]})
        records.append({"section": "tier3_ci", "metric": "gap_Ridge_minus_Mut",
                        "model": "", "tier": "d>=3", "N": N, "value": gap})
        records.append({"section": "tier3_ci", "metric": "gap_ci95",
                        "model": "", "tier": "d>=3", "N": N, "value": gap_ci})
        print(f"  N={N}: Ridge={r['mean']:.2f}±{r['ci']:.2f}  "
              f"Mut={m['mean']:.2f}±{m['ci']:.2f}  gap={gap:+.2f}±{gap_ci:.2f} [{verdict}]")

    # (C) inflation factor: Ridge rho at d=1 vs d>=5, READ FROM the E2g artifacts.
    # These four numbers were typed in as literals until 2026-11-16 and persisted
    # to this CSV, which made unsourced constants look like computed results. One
    # of them (full-CDR d>=5) was wrong by 0.015 and nothing could have caught it.
    print("\n(C) Correlation-inflation factor (Ridge rho d=1 / d>=5):")
    for basis, fname in (("fullCDR", "absci_e2g_dist_stratified_fullcdr.csv"),
                         ("HCDR3", "absci_e2g_dist_stratified.csv")):
        g = pd.read_csv(result_path(fname))
        g = g[(g["metric"] == "spearman_rho") & (g["method"] == "Ridge(compact)")]
        d1 = g[g["dist_bin"] == "1"].iloc[0]
        d5 = g[g["dist_bin"] == ">=5"].iloc[0]
        infl = d1["mean"] / d5["mean"]
        for k, v in ((f"rho_d1_{basis}", d1["mean"]), (f"rho_d1_ci_{basis}", d1["ci"]),
                     (f"rho_dge5_{basis}", d5["mean"]), (f"rho_dge5_ci_{basis}", d5["ci"]),
                     (f"inflation_{basis}", infl)):
            records.append({"section": "inflation", "metric": k,
                            "model": "Ridge(compact)", "tier": "", "N": "", "value": v})
        print(f"  {basis:<8} {d1['mean']:.3f}+/-{d1['ci']:.3f} / "
              f"{d5['mean']:.3f}+/-{d5['ci']:.3f} = {infl:.2f}x")

    pd.DataFrame(records, columns=["section", "metric", "model", "tier", "N", "value"]
                 ).to_csv(OUT_CSV, index=False)
    print(f"\nSaved {len(records)} rows -> {os.path.relpath(OUT_CSV, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
