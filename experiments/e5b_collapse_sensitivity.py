#!/usr/bin/env python3
"""
E5b — does collapsing the pool to unique CDR-H3 change any earlier finding?

E5 collapses the Absci pool to one row per CDR-H3 before comparing scorers,
because every scorer in that comparison reads CDR-H3 and nothing else, and 17
CDR-H3s recur across 43 rows (differing only in HCDR1/HCDR2). Findings 0-3 use
the *same* CDR-H3-only scorers on the full 1,266-row pool and are **not**
collapsed. That asymmetry is deliberate -- those findings are claims about
variants, and the structure arm's `antifold_fullcdr` genuinely reads all three
CDRs, so collapsing would destroy information there -- but a deliberate
inconsistency still has to be shown to be harmless rather than asserted to be.

This script applies the E5 transform to the finding-0 metrics and reports the
difference. It runs on the committed scored CSV and loads no model.

What to watch for, stated before running: the finding-0 claim is a *reversal*
(the mutation counter holds across the two positive tiers while every PLM
falls, AbLang to below chance). The collapse would matter if it moved an AUROC
across 0.5, closed the counter-vs-PLM gap, or changed n_pos in either tier.
A uniform small shift with the ordering intact would mean the basis is not what
carries the finding.

Run (plm env): python experiments/e5b_collapse_sensitivity.py
Output: results/absci/absci_e5b_collapse_sensitivity.csv, stdout.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from evaluation.cdr import collapse_to_hcdr3  # noqa: E402
from evaluation.improver_metrics import improver_mask, near_improver_mask  # noqa: E402
from evaluation.paths import result_path  # noqa: E402

#: Scorers in the finding-0 comparison. All read CDR-H3 only, which is what
#: makes the collapse applicable to them at all.
SCORERS = (
    ("MutCount", None),
    ("BLOSUM62", "BLOSUM62_score"),
    ("ESM-2", "ESM2_score"),
    ("AbLang", "AbLang_score"),
    ("AntiBERTy", "AntiBERTy_score"),
)
#: Columns the collapse must find constant within a CDR-H3 group.
CONSTANT = ("NumMutations", "BLOSUM62_score", "ESM2_score",
            "AbLang_score", "AntiBERTy_score")


def tier_aurocs(df: pd.DataFrame, parent: float) -> dict[tuple[str, str], float]:
    """AUROC per (scorer, tier) on one pool.

    Parameters
    ----------
    df : pandas.DataFrame
        Scored variants carrying `neg_log_Kd` and the scorer columns.
    parent : float
        Parent neg_log_Kd, for the strict improver tier.

    Returns
    -------
    dict
        Maps (scorer name, tier) to AUROC. Tiers are "binders" and "near".
    """
    fit = df["neg_log_Kd"].values
    tiers = {"binders": np.isfinite(fit), "near": near_improver_mask(fit, 0.10)}
    out: dict[tuple[str, str], float] = {}
    for name, col in SCORERS:
        score = (-df["NumMutations"].values.astype(float) if col is None
                 else df[col].values)
        for tier, mask in tiers.items():
            out[(name, tier)] = roc_auc_score(mask.astype(int), score)
    return out


def main() -> int:
    """Compare finding-0 AUROCs on the full pool and the collapsed pool."""
    df = pd.read_csv(result_path("absci_all_scored.csv"))
    parent = float(df.loc[df["NumMutations"] == 0, "neg_log_Kd"].iloc[0])
    pool = collapse_to_hcdr3(df, constant=CONSTANT, label=None)

    full, coll = tier_aurocs(df, parent), tier_aurocs(pool, parent)
    for label, d in (("full pool", df), ("collapsed", pool)):
        fit = d["neg_log_Kd"].values
        print(f"[{label:9s}] n = {len(d):5d}  binders {int(np.isfinite(fit).sum()):4d}"
              f"  near {int(near_improver_mask(fit, 0.10).sum()):3d}"
              f"  strict {int(improver_mask(fit, parent).sum()):2d}")

    rows = []
    print(f"\n{'scorer':<12}{'tier':<9}{'full':>8}{'collapsed':>11}{'delta':>9}")
    for (name, tier), a in full.items():
        b = coll[(name, tier)]
        rows.append({"scorer": name, "tier": tier, "n_full": len(df),
                     "n_collapsed": len(pool), "auroc_full": a,
                     "auroc_collapsed": b, "delta": b - a})
        print(f"{name:<12}{tier:<9}{a:>8.3f}{b:>11.3f}{b - a:>+9.3f}")

    worst = max(rows, key=lambda r: abs(r["delta"]))
    crossed = [r for r in rows
               if (r["auroc_full"] - 0.5) * (r["auroc_collapsed"] - 0.5) < 0]
    print(f"\nlargest shift: {worst['scorer']} ({worst['tier']}) "
          f"{worst['delta']:+.3f}")
    print(f"AUROCs crossing 0.5: {len(crossed)}")

    out = result_path("absci_e5b_collapse_sensitivity.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {len(rows)} rows -> {os.path.relpath(out, PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
