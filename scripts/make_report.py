#!/usr/bin/env python3
"""
Regenerate the full results report from the committed artifacts.

The README used to carry every table. That made it ~480 lines, and a reader
looking for the headline had to find it among the stratifications, sensitivity
checks and basis caveats that exist to make the headline defensible. The
defensibility still matters -- it is most of the value here -- but it does not
belong in a landing page.

So the division is: the README shows the key results, and this script regenerates
everything, from the CSVs in `results/` rather than from prose. Anyone who clones
the repository runs it and gets the complete report, byte-identical to the one
the maintainer sees, because it is derived from the same committed artifacts.

Deliberately reads `results/` only. It does not need the raw datasets, the model
weights, a GPU, or the scorer dependencies -- the measured values the source
authors own are not redistributed here, and this report is built entirely from
computed columns. That is also why it cannot regenerate numbers that were never
persisted; anything missing from `results/` is missing from the report, by
design, and `docs/numbers.json` records which claims resolve to which artifact.

Run:    python scripts/make_report.py [--out REPORT.md]
Output: REPORT.md (gitignored; regenerate rather than commit)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from datetime import date

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

RESULTS = os.path.join(PROJECT_ROOT, "results")


def read_csv(rel: str) -> list[dict[str, str]]:
    """Read one artifact, or return [] if it is absent.

    Parameters
    ----------
    rel : str
        Path relative to `results/`.

    Returns
    -------
    list of dict
        Rows, or an empty list when the artifact is not present.
    """
    path = os.path.join(RESULTS, rel)
    if not os.path.exists(path):
        return []
    with io.open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def table(rows: list[dict[str, str]], cols: list[str], fmt: dict[str, str] | None = None) -> str:
    """Render rows as a markdown table, formatting numeric columns.

    Parameters
    ----------
    rows : list of dict
        Rows to render.
    cols : list of str
        Columns to include, in order.
    fmt : dict, optional
        Column name to format spec, e.g. {"auroc": ".3f"}.

    Returns
    -------
    str
        Markdown table, or a note when there is nothing to render.
    """
    if not rows:
        return "_artifact not present in this checkout_\n"
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if c in fmt and v not in ("", None):
                try:
                    v = format(float(v), fmt[c])
                except ValueError:
                    pass
            cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def section(title: str, body: str, artifact: str = "") -> str:
    """One report section, always naming the artifact it came from."""
    head = f"\n## {title}\n\n"
    if artifact:
        head += f"Source: `results/{artifact}`\n\n"
    return head + body


def main() -> int:
    """Build the full report from every artifact present."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "REPORT.md"))
    args = ap.parse_args()

    parts: list[str] = []
    parts.append(
        f"# Full results report\n\n"
        f"Generated {date.today().isoformat()} by `scripts/make_report.py` from the "
        f"CSVs in `results/`. Nothing here is typed by hand.\n\n"
        f"The README carries the key results only. This is everything, including "
        f"the stratifications, sensitivity checks and basis caveats that make the "
        f"headline defensible but would bury it on a landing page.\n\n"
        f"Built from computed columns alone: no raw data, model weights, GPU or "
        f"scorer dependencies are required. Measured values belonging to the "
        f"source authors are not redistributed — see `data/provenance.json` for "
        f"what may be republished per dataset, and `data/raw/README.md` for how to "
        f"restore the measurements locally.\n"
    )

    parts.append(section(
        "Improver retrieval, cross-fitted (Absci)",
        table(read_csv("absci/absci_finetune_improver.csv"),
              ["scorer", "tier", "n_pos", "auroc", "lo", "hi", "se_delta", "mw_p_enrich"],
              {"auroc": ".4f", "lo": ".3f", "hi": ".3f", "se_delta": ".4f", "mw_p_enrich": ".3g"}),
        "absci/absci_finetune_improver.csv"))

    parts.append(section(
        "Label definition: the same scores under two positive sets",
        table(read_csv("absci/absci_mason_mechanism.csv"),
              ["condition", "n_pos", "mutcount_auroc", "ESM-2_auroc", "AbLang_auroc",
               "AntiBERTy_auroc", "AbLang_vs_mut_delta", "AbLang_vs_mut_p"],
              {"mutcount_auroc": ".3f", "ESM-2_auroc": ".3f", "AbLang_auroc": ".3f",
               "AntiBERTy_auroc": ".3f", "AbLang_vs_mut_delta": "+.3f",
               "AbLang_vs_mut_p": ".3g"}),
        "absci/absci_mason_mechanism.csv"))

    parts.append(section(
        "Structure: inverse folding under a mutation-count control",
        table([r for r in read_csv("absci/absci_e4b_fullcdr.csv")
               if r.get("section") in ("partial_corr", "count_corr")],
              ["section", "metric", "model", "value"], {"value": "+.4f"}),
        "absci/absci_e4b_fullcdr.csv"))

    parts.append(section(
        "Distance-stratified: correlation against discovery",
        table(read_csv("absci/absci_e2g_dist_stratified_fullcdr.csv"),
              ["metric", "method", "dist_bin", "mean", "ci", "count"],
              {"mean": ".4f", "ci": ".4f"}),
        "absci/absci_e2g_dist_stratified_fullcdr.csv"))

    parts.append(section(
        "KyDab zero-shot, per antigen (FDR-corrected)",
        table(read_csv("kydab/kydab_eval_per_antigen.csv"),
              ["scorer", "antigen", "n", "rho", "ci_lo", "ci_hi", "q_fdr",
               "sig_stat", "sig_meaningful"],
              {"rho": "+.3f", "ci_lo": "+.3f", "ci_hi": "+.3f", "q_fdr": ".3g"}),
        "kydab/kydab_eval_per_antigen.csv"))

    parts.append(section(
        "KyDab: do the fine-tune and its evaluation describe the same antibodies?",
        table(read_csv("kydab/kydab_pool_parity.csv"),
              ["antigen", "quantity", "n_train", "n_eval", "n_train_only",
               "n_labels_differ", "max_abs_label_diff", "filter", "cdrh3_verdict"],
              {"max_abs_label_diff": ".3f"}),
        "kydab/kydab_pool_parity.csv"))

    parts.append(section(
        "KyDab zero-shot audit: length collinearity and partial correlations",
        table(read_csv("kydab/kydab_zeroshot_audit.csv"),
              ["antigen", "scorer", "quantity", "n", "rho", "rho_partial", "p_partial"],
              {"rho": "+.3f", "rho_partial": "+.3f", "p_partial": ".3g"}),
        "kydab/kydab_zeroshot_audit.csv"))

    parts.append(section(
        "Collapse sensitivity (e5b)",
        table(read_csv("absci/absci_e5b_collapse_sensitivity.csv"),
              list(read_csv("absci/absci_e5b_collapse_sensitivity.csv")[0].keys())
              if read_csv("absci/absci_e5b_collapse_sensitivity.csv") else []),
        "absci/absci_e5b_collapse_sensitivity.csv"))

    # The correction log, moved off the landing page but not abbreviated.
    corr = os.path.join(PROJECT_ROOT, "docs", "corrections.md")
    if os.path.exists(corr):
        text = io.open(corr, encoding="utf-8").read()
        body_only = text.split("## Log", 1)[-1] if "## Log" in text else text
        parts.append(section(
            "Corrections",
            "Every number this project has had to correct, and why. Inlined from "
            "`docs/corrections.md`.\n" + body_only))

    # Which claims resolve to which artifact.
    reg_path = os.path.join(PROJECT_ROOT, "docs", "numbers.json")
    if os.path.exists(reg_path):
        reg = json.load(io.open(reg_path, encoding="utf-8")).get("numbers", {})
        # An entry points at one artifact or several; a range over two splits is
        # registered with `artifacts`. Reading only `artifact` raised KeyError the
        # first time such an entry existed, which CI caught and local runs did
        # not, because the report had not been regenerated since.
        rows = [{"key": k,
                 "display": e["display"],
                 "artifact": ", ".join(e.get("artifacts") or [e.get("artifact", "")]),
                 "aggregate": e.get("aggregate", "cell"),
                 "basis": e.get("basis", ""),
                 "row_set": e.get("row_set", "")}
                for k, e in sorted(reg.items())]
        parts.append(section(
            "Registered numbers and their sources",
            "Every number below is re-derived from its artifact on each commit by "
            "`lab_notebook/tools/check_numbers.py`; the registry stores pointers, "
            "not values.\n\n"
            + table(rows, ["key", "display", "aggregate", "artifact", "basis", "row_set"])))

    body = "\n".join(parts)
    io.open(args.out, "w", encoding="utf-8").write(body)
    n_tables = body.count("\n|---")
    print(f"Wrote {os.path.relpath(args.out, PROJECT_ROOT)} — "
          f"{len(body.splitlines())} lines, {n_tables} tables")
    missing = body.count("_artifact not present in this checkout_")
    if missing:
        print(f"  {missing} section(s) had no artifact in this checkout")
    return 0


if __name__ == "__main__":
    sys.exit(main())
