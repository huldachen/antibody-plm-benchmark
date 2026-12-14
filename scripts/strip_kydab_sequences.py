#!/usr/bin/env python3
"""
Replace KyDab antibody sequences with a join key before promotion.

KyDab is not a CC-BY dataset, whatever its preprint says. The platform's Terms
and Conditions are a binding agreement with Kymab Limited, and they are explicit:
the licence is "one-time ... non-transferable, non-sub-licensable" and covers
downloading **one copy** (section 4.2); the User "shall not transfer or permit
access to the Data to any third party other than the Authorized Users" (5.2) and
must ensure the Data "is not disclosed, used, modified, transferred or sold to
any third party in any manner whatsoever" (4.5). "Data" is defined as anything
obtained through the Platform (1.1(h)), which includes the sequences.

Publication *is* permitted -- section 7.1 grants the right to publish Derivative
Work "without any restriction" -- but Derivative Work is defined (1.1(i)) as
results "sufficiently different from such Data that such Data cannot be reverse
engineered or otherwise identified" from them. Computed scores, correlations and
AUROCs clear that bar. 837 verbatim heavy chains do not: they are the Data.

So the measured Kd was already being stripped before promotion and the sequences
were not, because `check_public_safety.py` only ever looked for measurement
columns. This script does for sequences what was already being done by hand for
affinities, and the guard now has a matching rule.

The join key is the first 12 hex characters of the SHA-256 of the full heavy
chain, so anyone who accepts KyDab's terms and downloads their own copy can
reproduce every row exactly:

    import hashlib
    key = hashlib.sha256(heavy_seq.encode()).hexdigest()[:12]

That keeps the artifact reproducible without redistributing a single residue.
Section 7.2 additionally requires that any public communication of the Data
indicate its source, which `data/raw/README.md` and the public README do.

Run (plm env): python scripts/strip_kydab_sequences.py --public /path/to/github
Exit: 0 on success; writes in place in the public tree.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

#: Columns holding verbatim KyDab sequence, by file. Everything else is derived.
SEQUENCE_COLUMNS = {
    "kydab_scores.csv": ("heavy_seq", "heavy_cdr3"),
    "kydab_typhi01_finetune_oof.csv": ("heavy_cdr3",),
    "kydab_pertussis_finetune_oof.csv": ("heavy_cdr3",),
    "kydab_pool_parity.csv": ("cdrh3",),
}

#: Which column the join key is derived from, when the file has no heavy_seq.
KEY_SOURCE = {
    "kydab_scores.csv": "heavy_seq",
    "kydab_typhi01_finetune_oof.csv": "heavy_cdr3",
    "kydab_pertussis_finetune_oof.csv": "heavy_cdr3",
    "kydab_pool_parity.csv": "cdrh3",
}


def seq_key(seq: str) -> str:
    """Stable 12-hex join key for a sequence.

    Parameters
    ----------
    seq : str
        Amino-acid sequence.

    Returns
    -------
    str
        First 12 hex characters of its SHA-256 digest, or "" for an empty input.
    """
    seq = (seq or "").strip()
    return hashlib.sha256(seq.encode()).hexdigest()[:12] if seq else ""


def strip_file(path: str, name: str) -> tuple[int, int]:
    """Rewrite one CSV in place, replacing sequence columns with a join key.

    Parameters
    ----------
    path : str
        Absolute path to the public copy.
    name : str
        Bare filename, used to look up which columns to strip.

    Returns
    -------
    tuple of (int, int)
        (rows rewritten, distinct sequences removed).
    """
    with io.open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return 0, 0

    drop = [c for c in SEQUENCE_COLUMNS[name] if c in rows[0]]
    if not drop:
        return 0, 0
    source = KEY_SOURCE[name]
    distinct = {str(r.get(source, "")) for r in rows if r.get(source)}

    fields = [c for c in rows[0] if c not in drop]
    fields.insert(0, "kydab_seq_key")
    out: list[dict[str, str]] = []
    for r in rows:
        new = {k: v for k, v in r.items() if k not in drop}
        new["kydab_seq_key"] = seq_key(str(r.get(source, "")))
        out.append(new)

    with io.open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    return len(out), len(distinct)


def main() -> int:
    """Strip sequences from every KyDab artifact in the public tree."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--public", required=True,
                    help="Path to the antibody-plm-benchmark.github tree")
    args = ap.parse_args()

    total_rows = total_seqs = 0
    for name in sorted(SEQUENCE_COLUMNS):
        path = os.path.join(args.public, "results", "kydab", name)
        if not os.path.exists(path):
            print(f"[skip] {name}: not present in the public tree")
            continue
        n_rows, n_seqs = strip_file(path, name)
        if n_rows:
            print(f"[strip] {name}: {n_rows} rows, {n_seqs} distinct sequences "
                  f"removed -> kydab_seq_key")
            total_rows += n_rows
            total_seqs += n_seqs
        else:
            print(f"[ok] {name}: already stripped")
    print(f"\n{total_seqs} distinct KyDab sequences removed across "
          f"{total_rows} rows. Scores, lengths and every derived statistic are "
          f"untouched -- those are Derivative Work and publishable under 7.1.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
