#!/usr/bin/env python3
"""
Do the KyDab fine-tune and its evaluation describe the same antibodies?

`training/dataloader.py` claimed they did -- "Same filters as
experiments/kydab_eval.py, so the fine-tuned model and the published zero-shot
scores describe the same rows". They do not. `kydab_typhi01_finetune_oof.csv`
holds 374 unique CDR-H3; `kydab_scores.csv` holds 365 for typhi-01. Nine
antibodies were trained on and then never scored, and nothing in the repository
said so.

Both loaders start from the same processed CSV, and `kydab_eval.load_kydab`
applies three filters the training loader does not:

* non-canonical residues in `heavy_seq` -- AbLang-1, AbLang-2 and AntiBERTy
  reject `X` and `*`, so the eval drops those antibodies to keep every scorer
  on one set;
* `len(heavy_seq) <= 158` -- AbLang heavy has PositionEmbeddings(160, ...) and
  crashes above it;
* `neg_log_Kd < 30`, i.e. Kd below 1e-30 M, which is not a measurement.

The two also dedup differently: the eval collapses by (project, heavy_seq),
keeping each antibody's best Kd, then the e6 comparison averages across
antibodies sharing a CDR-H3; training averages every raw assay row per CDR-H3
in one step. So a CDR-H3 can carry one label in training and another in the
evaluation it is scored against.

This tool quantifies both gaps, per antigen, and attributes every
train-only CDR-H3 to the filter that removed it.

What each outcome means, fixed before running:

* If the dropped antibodies are concentrated at one end of the affinity range,
  the eval population is biased and the published rho needs that caveat. (The
  filters are applied to every scorer equally, so no scorer is advantaged --
  but the population it generalises to would be narrower than claimed.)
* If the labels disagree materially -- say a tenth of rows off by more than an
  order of magnitude in Kd -- then the model is optimised toward one target and
  scored against another, which attenuates the measured rho and would make the
  published LoRA number an underestimate.
* If the dropped rows are few and the labels agree closely, the published
  numbers stand and what needs fixing is the false comment, not the result.

Run (plm env): python experiments/kydab_pool_parity.py
Output: results/kydab/kydab_pool_parity.csv, stdout.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from experiments.kydab_eval import KYDAB_CSV, load_kydab  # noqa: E402
from evaluation.cdr import validate_cdrh3  # noqa: E402
from training.dataloader import load_dataframe  # noqa: E402

ANTIGENS = ("malaria-csp-01", "malaria-csp-02", "pertussis", "typhi-01")
CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")
ABLANG_MAX_LEN = 158
KD_CEILING = 30.0


def attribute(row: pd.Series) -> str:
    """Name the `load_kydab` filter that would remove this source row.

    Parameters
    ----------
    row : pandas.Series
        A row of the processed KyDab CSV.

    Returns
    -------
    str
        Filter name, or "not-filtered" if none applies.
    """
    seq = str(row["heavy_seq"])
    bad = sorted({c for c in seq.upper() if c not in CANONICAL})
    if bad:
        return f"non-canonical-AA{''.join(bad)}"
    if len(seq) > ABLANG_MAX_LEN:
        return f"heavy_seq-len-{len(seq)}>{ABLANG_MAX_LEN}"
    if not np.isfinite(row["neg_log_Kd"]) or row["neg_log_Kd"] >= KD_CEILING:
        return "neg_log_Kd>=30-or-nonfinite"
    return "not-filtered"


def main() -> int:
    """Compare the training and evaluation pools for every KyDab antigen.

    Returns
    -------
    int
        Process exit status; 0 on success.
    """
    raw = pd.read_csv(KYDAB_CSV)
    scores = pd.read_csv(os.path.join(PROJECT_ROOT, "results", "kydab",
                                      "kydab_scores.csv"))
    full_eval = load_kydab()
    rows: list[dict[str, object]] = []

    print(f"\n{'antigen':<16}{'train':>7}{'eval':>7}{'train-only':>12}"
          f"{'labels differ':>15}{'max |diff|':>12}")
    for antigen in ANTIGENS:
        train, spec = load_dataframe("kydab", "regression", antigen=antigen)
        ev = scores[scores["project"] == antigen]
        ev_agg = ev.groupby("heavy_cdr3", as_index=False)["neg_log_Kd"].mean()

        train_only = sorted(set(train["heavy_cdr3"]) - set(ev["heavy_cdr3"]))
        merged = train.merge(ev_agg, on="heavy_cdr3", suffixes=("_train", "_eval"))
        diff = (merged["neg_log_Kd_train"] - merged["neg_log_Kd_eval"]).abs()
        n_diff = int((diff > 1e-9).sum())
        max_diff = float(diff.max()) if len(diff) else float("nan")

        print(f"{antigen:<16}{len(train):>7}{ev_agg.shape[0]:>7}"
              f"{len(train_only):>12}{n_diff:>15}{max_diff:>12.3f}")

        rows.append({"antigen": antigen, "quantity": "pool_sizes",
                     "n_train": len(train), "n_eval": ev_agg.shape[0],
                     "n_train_only": len(train_only), "n_labels_differ": n_diff,
                     "max_abs_label_diff": max_diff,
                     "cdrh3": "", "filter": "", "median_affinity": np.nan,
                     "cdrh3_verdict": ""})

        for cdr3 in train_only:
            src = raw[(raw["project"] == antigen) & (raw["heavy_cdr3"] == cdr3)]
            reason = attribute(src.iloc[0]) if len(src) else "absent-from-source"
            # No per-antibody affinity here. These are measured Kd values for
            # named third-party antibodies -- source data, not a derived metric,
            # and check_public_safety.py is right to reject them. The bias
            # question needs a group median, not 10 measurements.
            # Two different questions, kept apart: `filter` is which load_kydab
            # filter removed the row (all of them act on the parent chain), and
            # `cdrh3_verdict` is whether the CDR-H3 itself is defective. They
            # disagree on two sequences whose CDR-H3 is perfectly good and whose
            # parent chain carries an X or * elsewhere.
            verdict = (validate_cdrh3(cdr3, str(src.iloc[0]["heavy_seq"]))
                       if len(src) else "absent-from-source") or "valid-cdrh3"
            rows.append({"antigen": antigen, "quantity": "train_only_cdrh3",
                         "n_train": np.nan, "n_eval": np.nan,
                         "n_train_only": np.nan, "n_labels_differ": np.nan,
                         "max_abs_label_diff": np.nan,
                         "cdrh3": cdr3, "filter": reason,
                         "median_affinity": np.nan, "cdrh3_verdict": verdict})

    dropped = [r for r in rows if r["quantity"] == "train_only_cdrh3"]
    print(f"\nTrain-only CDR-H3, by the filter that removed them ({len(dropped)} total):")
    by_filter: dict[str, int] = {}
    for r in dropped:
        by_filter[str(r["filter"])] = by_filter.get(str(r["filter"]), 0) + 1
    for name, count in sorted(by_filter.items(), key=lambda kv: -kv[1]):
        print(f"  {count:>3}  {name}")

    if dropped:
        # Is the drop affinity-biased? Compare group medians only -- never the
        # per-antibody values, which are the source measurement itself.
        keys = {(str(r["antigen"]), str(r["cdrh3"])) for r in dropped}
        mask = raw.apply(lambda r: (str(r["project"]), str(r["heavy_cdr3"])) in keys, axis=1)
        med_dropped = float(raw.loc[mask, "neg_log_Kd"].median())
        med_kept = float(full_eval["neg_log_Kd"].median())
        print("\nIs the drop affinity-biased? Group medians only:")
        print(f"  dropped  n={len(keys):>4}  median neg_log_Kd {med_dropped:.2f}")
        print(f"  kept     n={len(full_eval):>4}  median neg_log_Kd {med_kept:.2f}")
        for label, n, med in (("dropped", len(keys), med_dropped),
                              ("kept", len(full_eval), med_kept)):
            rows.append({"antigen": "ALL", "quantity": f"affinity_median_{label}",
                         "n_train": n, "n_eval": np.nan, "n_train_only": np.nan,
                         "n_labels_differ": np.nan, "max_abs_label_diff": np.nan,
                         "cdrh3": "", "filter": "", "median_affinity": med,
                         "cdrh3_verdict": ""})

    out = os.path.join(PROJECT_ROOT, "results", "kydab", "kydab_pool_parity.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {len(rows)} rows -> {os.path.relpath(out, PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
