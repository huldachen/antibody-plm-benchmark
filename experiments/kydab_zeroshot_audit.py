#!/usr/bin/env python3
"""
Audit the two things `kydab_eval.py`'s FDR table cannot say about itself.

`results/kydab/kydab_eval_per_antigen.csv` runs 7 scorers against 4 antigens and
corrects 28 tests for FDR. Six rows survive at q < 0.05. Read off the table, that
is "six generalisation results", and it would be wrong twice over:

1. **Two of the six are the same variable.** `cdrh3_length` and `vh_length` are
   reported as separate scorers and return *identical* rho, p and CI on
   malaria-csp-01. They are not two baselines agreeing; in these panels the
   framework is near-constant and VH length is CDR-H3 length plus a constant.
   Quoting both as independent survivors double-counts one finding, and the FDR
   correction is computed over 28 tests that are not 28 independent tests.

2. **The one large PLM effect may be length wearing a PLM's coat.** AbLang's
   rho = -0.588 on malaria-csp-01 sits on the same 22 antibodies where length
   alone gives -0.614. The obvious reading is that AbLang is recovering length.
   Partial Spearman, controlling for CDR-H3 length, is what decides it.

What each outcome means, fixed before running (the numbers are not yet computed):

* If the partial rho collapses toward 0, the only large PLM result on KyDab is a
  length artifact, and the section must say so outright.
* If it survives near -0.588, AbLang is tracking something length does not
  explain, and the honest caveat is n = 22, not confounding. The claim stays weak
  either way -- 22 antibodies cannot carry a generalisation result -- but *which*
  weakness applies changes what the README is allowed to say.
* If the two length columns turn out to be genuinely distinct on some antigen,
  claim 1 is wrong there and those survivors stand as separate results.

Run (plm env): python experiments/kydab_zeroshot_audit.py
Output: results/kydab/kydab_zeroshot_audit.csv, stdout.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from evaluation.metrics import partial_spearman  # noqa: E402

ANTIGENS = ("malaria-csp-01", "malaria-csp-02", "pertussis", "typhi-01")
PLMS = ("esm2_pll", "ablang_pll", "antiberty_pll", "ablang2_pll")
FITNESS = "neg_log_Kd"


def result_path(name: str) -> str:
    """Absolute path to a file in `results/kydab/`.

    Parameters
    ----------
    name : str
        Bare filename.

    Returns
    -------
    str
        Absolute path under `results/kydab/`.
    """
    return os.path.join(PROJECT_ROOT, "results", "kydab", name)


def main() -> int:
    """Re-derive the length collinearity and length-controlled rho per antigen.

    Returns
    -------
    int
        Process exit status; 0 on success.
    """
    scores = pd.read_csv(result_path("kydab_scores.csv"))
    rows: list[dict[str, object]] = []

    print("Are the two length baselines one variable?\n")
    print(f"{'antigen':<16}{'n':>5}{'distinct VH-CDRH3':>20}{'rho(VH,CDRH3)':>16}")
    for antigen in ANTIGENS:
        sub = scores[scores["project"] == antigen]
        gap = (sub["vh_length"] - sub["cdrh3_length"]).round().astype(int)
        rho = float(stats.spearmanr(sub["vh_length"], sub["cdrh3_length"]).statistic)
        print(f"{antigen:<16}{len(sub):>5}{gap.nunique():>20}{rho:>+16.3f}")
        rows.append({"antigen": antigen, "n": len(sub), "scorer": "vh_length",
                     "quantity": "collinearity_with_cdrh3_length",
                     "rho": rho, "rho_partial": np.nan, "p_partial": np.nan,
                     "n_distinct_gap": int(gap.nunique())})

    print("\nDoes any PLM signal survive controlling for CDR-H3 length?\n")
    print(f"{'antigen':<16}{'scorer':<16}{'rho':>9}{'rho|len':>10}{'p|len':>11}")
    for antigen in ANTIGENS:
        sub = scores[scores["project"] == antigen]
        y = sub[FITNESS].values
        length = sub["cdrh3_length"].values
        for plm in PLMS:
            x = sub[plm].values
            rho = float(stats.spearmanr(x, y).statistic)
            pr, pp = partial_spearman(x, y, length)
            print(f"{antigen:<16}{plm:<16}{rho:>+9.3f}{pr:>+10.3f}{pp:>11.3g}")
            rows.append({"antigen": antigen, "n": len(sub), "scorer": plm,
                         "quantity": "rho_vs_neg_log_Kd",
                         "rho": rho, "rho_partial": float(pr),
                         "p_partial": float(pp), "n_distinct_gap": np.nan})

    out = result_path("kydab_zeroshot_audit.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {len(rows)} rows -> {os.path.relpath(out, PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
