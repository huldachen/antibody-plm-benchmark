#!/usr/bin/env python3
"""
Every dataset must declare what may be published about it, before it is.

On 2026-12-14 the public tree was found to be redistributing 837 KyDab heavy
chains and 1,480 CDR-H3 under a licence that forbids it. The failure was not a
bad decision -- nobody ever decided to publish them. `check_public_safety.py`
looked for measurement columns and nothing else, so sequences were never
considered, and the one person who had read KyDab's terms had read them months
earlier and kept the conclusion in their head.

The lesson generalises past this repository: the moment a new dataset is added,
somebody must answer two questions, and the answers must outlive the afternoon.

    1. May its sequences be redistributed?
    2. May its measurements be redistributed?

`data/provenance.json` holds those answers. This guard enforces them:

* a `results/<dataset>/` directory with no entry in the manifest fails the
  commit **in either tree** -- so a new dataset cannot be added without someone
  answering;
* in the **public** tree only, a dataset whose sequences may not be
  redistributed fails if any of its CSVs has a column that looks like amino
  acids, and one whose measurements may not be fails on the same measurement
  columns `check_public_safety.py` already knows.

The public/private split is the whole point and not a loophole. The private tree
is the working copy: it holds the measured Kd and the real sequences, because
that is what the analysis runs on. Enforcing the redistribution rules there would
block every commit, which is exactly what the first version of this guard did.
Tree is identified the same way `check_public_safety.py` does it, by the
directory suffix.

Standard library only: the pre-commit hook runs guards with whatever bare
`python3` is on PATH, which has no pandas and no PyYAML. That is why the
manifest is JSON.

v1 and deliberately shallow. It checks CSV columns in the public tree, which is
where the breach happened. It does not read docstrings, commit messages, encoded
payloads, or the provider's terms page. Those gaps are listed in the manifest's
`gaps_to_close` so they are visible rather than forgotten.

Run:  python lab_notebook/tools/check_data_provenance.py [repo-root]
Exit: 0 clean, 1 if a dataset is undeclared or publishes what it may not.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = os.path.join("data", "provenance.json")

#: A column is "sequence" if most of its values are long runs of residues.
AA_RUN = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY*X]{8,}$")
#: Same vocabulary as check_public_safety.py, kept deliberately in step.
MEASUREMENT = re.compile(
    r"^(kd|kd_nm|neg_log_kd|logenrichment|log_enrichment|agclass|binder|"
    r"read_count|reads|n_reads|y_true|label|labels)$", re.I)


def _git(root: str, *args: str) -> str:
    """Run git in `root`, ignoring inherited GIT_* environment."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.check_output(["git", "-C", root, *args], text=True, env=env)


def sequence_columns(path: str, limit: int = 200) -> list[str]:
    """Columns whose values look like amino-acid sequence.

    Parameters
    ----------
    path : str
        CSV to inspect.
    limit : int
        Rows to sample.

    Returns
    -------
    list of str
        Column names that look like sequence.
    """
    try:
        with io.open(path, encoding="utf-8", newline="") as fh:
            rows = []
            rd = csv.DictReader(fh)
            for i, r in enumerate(rd):
                if i >= limit:
                    break
                rows.append(r)
    except (OSError, UnicodeDecodeError, csv.Error):
        return []
    if not rows:
        return []
    out = []
    for col in rows[0]:
        vals = [str(r.get(col, "")).strip() for r in rows]
        vals = [v for v in vals if v]
        if vals and sum(1 for v in vals if AA_RUN.match(v)) > len(vals) * 0.5:
            out.append(col)
    return out



def _is_public_tree(root: str) -> bool:
    """Is this the published tree?

    Decided by content, not by directory name. The original heuristic was a
    `.github` directory suffix, which holds for the maintainer's working copy and
    for no clone on earth -- so in CI this guard identified the published artifact
    as the private tree and skipped every redistribution rule while printing OK.
    A guard that cannot fail is worse than no guard.

    `lab_notebook/` is never promoted, so its absence is the signal. `--public`
    and `--private` override it for anyone whose layout differs.

    Parameters
    ----------
    root : str
        Repository root to classify.

    Returns
    -------
    bool
        True when the tree looks like the published one.
    """
    import sys as _sys
    if "--public" in _sys.argv:
        return True
    if "--private" in _sys.argv:
        return False
    return not os.path.isdir(os.path.join(root, "lab_notebook"))


def main() -> int:
    """Check every results/ dataset against the provenance manifest."""
    root = sys.argv[1] if len(sys.argv) > 1 else PROJECT_ROOT
    is_public = _is_public_tree(root)
    manifest_path = os.path.join(root, MANIFEST)
    if not os.path.exists(manifest_path):
        print(f"[error] no {MANIFEST} -- every dataset must declare what may be "
              f"published about it")
        return 1
    with io.open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    declared = manifest.get("datasets", {})

    results_root = os.path.join(root, "results")
    if not os.path.isdir(results_root):
        print("[skip] no results/ directory")
        return 0
    present = sorted(d for d in os.listdir(results_root)
                     if os.path.isdir(os.path.join(results_root, d)))

    problems = 0
    undeclared = [d for d in present if d not in declared]
    for d in undeclared:
        print(f"[error] results/{d}/ has no entry in {MANIFEST}. Add one "
              f"answering whether its sequences and measurements may be "
              f"redistributed, before anything from it is published.")
        problems += 1

    if not is_public:
        kinds = ", ".join(f"{k} (seq {'ok' if v.get('redistribute_sequences') else 'withheld'}, "
                          f"meas {'ok' if v.get('redistribute_measurements') else 'withheld'})"
                          for k, v in sorted(declared.items()))
        print(f"[ok] private tree: {len(present)} dataset(s) declared -- {kinds}")
        print("[skip] redistribution rules apply to the public tree; this one "
              "holds the measurements and sequences the analysis runs on")
        if problems:
            print(f"\nFAILED: {problems} problem(s).")
            return 1
        print("\nOK: every dataset is declared.")
        return 0

    for name in present:
        if name not in declared:
            continue
        spec = declared[name]
        d = os.path.join(results_root, name)
        files = sorted(f for f in os.listdir(d) if f.endswith(".csv"))
        seq_hits, meas_hits = [], []
        for f in files:
            path = os.path.join(d, f)
            if not spec.get("redistribute_sequences", False):
                for col in sequence_columns(path):
                    seq_hits.append(f"{name}/{f}:{col}")
            if not spec.get("redistribute_measurements", False):
                try:
                    header = io.open(path, encoding="utf-8").readline().strip()
                except OSError:
                    continue
                for col in header.split(","):
                    if MEASUREMENT.match(col.strip()):
                        meas_hits.append(f"{name}/{f}:{col.strip()}")
        for h in seq_hits:
            print(f"[error] {h} publishes sequence, but {name} declares "
                  f"redistribute_sequences=false")
            problems += 1
        for h in meas_hits:
            print(f"[error] {h} publishes a measurement, but {name} declares "
                  f"redistribute_measurements=false")
            problems += 1
        if not seq_hits and not meas_hits:
            flags = []
            flags.append("seq " + ("ok" if spec.get("redistribute_sequences") else "withheld"))
            flags.append("meas " + ("ok" if spec.get("redistribute_measurements") else "withheld"))
            print(f"[ok] {name:8s} {len(files):2d} csv; {', '.join(flags)}; "
                  f"terms read {spec.get('terms_read_on', '?')}")

    gaps = manifest.get("gaps_to_close", [])
    if gaps:
        print(f"\n[note] {len(gaps)} known gap(s) in this check; see "
              f"{MANIFEST} -> gaps_to_close")

    if problems:
        print(f"\nFAILED: {problems} problem(s).")
        return 1
    print("\nOK: every dataset is declared, and nothing publishes what it may not.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
