#!/usr/bin/env python3
"""
Re-derive every registered number from its artifact, and check where it is cited.

`docs/numbers.json` records, for each load-bearing number, a pointer into a
committed CSV plus the `display` string prose is allowed to use. This tool does
three things:

1. **Derive.** Load the artifact, apply the selector, read the column, format it
   with the entry's `fmt`, and fail if it no longer equals `display`. This is the
   check that catches a rerun silently moving a published value.
2. **Trace.** Fail if a file listed in `cited_in` no longer contains `display`.
   An edit that changes a number in prose without updating the registry is then a
   failing commit rather than a discovery months later.
3. **Notice.** Report numbers that appear in prose but are registered nowhere.
   A notice, not a failure -- see the registry's own comment on why.

Known limit of check 2: it asks whether `display` occurs anywhere in the cited
file, not whether a particular sentence is right. `0.900` occurs three times in
README.md, so editing one table cell is not caught. It catches a value being
retired across a file, which is the p = 0.995 failure; it does not catch a typo
in one of several identical-looking cells.

Why this exists, in one line each: p = 0.995 survived in three places after the
value changed; three different ratios were all written "1.4x" or "1.5x"; a
standard error quoted in a talk existed only in stdout; two mutation-count bases
were quoted against each other; 374 antibodies were trained on and 365
evaluated. One missing abstraction, five symptoms.

Standard library only -- the hook runs guards with bare `python3`, which has no
pandas. That is also why the registry is JSON.

Run:  python lab_notebook/tools/check_numbers.py [repo-root]
Exit: 0 clean, 1 if a registered number drifted or a citation vanished.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REGISTRY = os.path.join("docs", "numbers.json")

#: Prose uses a typographic minus (U+2212); artifacts and this registry use
#: ASCII. Normalise before any comparison -- the first run of this guard reported
#: three false failures for exactly this reason.
MINUS = "\u2212"


def norm(text: str) -> str:
    """Normalise typographic minus to ASCII so prose and artifacts compare."""
    return text.replace(MINUS, "-")


#: Prose numbers worth noticing: 3+ significant digits, or a p-value.
PROSE_NUMBER = re.compile(r"(?<![\w.])([+-]?\d+\.\d{2,})(?![\w])")
#: Files whose numbers are in scope for the unregistered notice.
SCAN = ("README.md",)


def derive(root: str, entry: dict) -> tuple[str, str]:
    """Read one registered number out of its artifact.

    Parameters
    ----------
    root : str
        Repository root.
    entry : dict
        Registry entry with `artifact`, `select`, `column` and `fmt`.

    Returns
    -------
    tuple of (str, str)
        (formatted value, error message). Exactly one is non-empty.
    """
    path = os.path.join(root, entry["artifact"])
    if not os.path.exists(path):
        return "", f"artifact missing: {entry['artifact']}"
    with io.open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    sel = entry["select"]
    hits = [r for r in rows if all(str(r.get(k, "")) == v for k, v in sel.items())]
    if len(hits) != 1:
        return "", (f"selector matched {len(hits)} rows, expected exactly 1: "
                    f"{sel} in {entry['artifact']}")
    raw = hits[0].get(entry["column"], "")
    if raw in ("", None):
        return "", f"column {entry['column']!r} is empty in the selected row"
    try:
        val = float(raw)
    except ValueError:
        return "", f"column {entry['column']!r} is not numeric: {raw!r}"
    return format(val, entry["fmt"]), ""


def main() -> int:
    """Check every registered number against its artifact and its citations."""
    root = sys.argv[1] if len(sys.argv) > 1 else PROJECT_ROOT
    reg_path = os.path.join(root, REGISTRY)
    if not os.path.exists(reg_path):
        print(f"[skip] no {REGISTRY} in this tree")
        return 0
    with io.open(reg_path, encoding="utf-8") as fh:
        registry = json.load(fh)
    numbers = registry.get("numbers", {})

    problems = 0
    registered_displays: set[str] = set()
    for key, entry in sorted(numbers.items()):
        got, err = derive(root, entry)
        if err:
            print(f"[error] {key}: {err}")
            problems += 1
            continue
        want = entry["display"]
        registered_displays.add(want.lstrip("+"))
        if got != want:
            print(f"[error] {key}: artifact gives {got}, registry says {want} "
                  f"-- {entry['artifact']} ({entry.get('row_set', '?')})")
            problems += 1
            continue

        # Prose rounds differently in different places, legitimately. Each
        # alternative is re-derived at its own precision rather than trusted, so
        # alt_display cannot smuggle in a wrong number.
        accept = [want]
        bad_alt = False
        for alt in entry.get("alt_display", []):
            again, err2 = derive(root, {**entry, "fmt": alt["fmt"]})
            if err2 or again != alt["display"]:
                print(f"[error] {key}: alt_display {alt['display']} does not "
                      f"round from the artifact (it gives {again or err2})")
                problems += 1
                bad_alt = True
                continue
            accept.append(alt["display"])
            registered_displays.add(alt["display"].lstrip("+"))
        if bad_alt:
            continue

        missing = []
        for rel in entry.get("cited_in", []):
            p = os.path.join(root, rel)
            if not os.path.exists(p):
                continue
            body = norm(io.open(p, encoding="utf-8").read())
            if not any(norm(a.lstrip("+")) in body for a in accept):
                missing.append(rel)
        if missing:
            print(f"[error] {key}: {want} no longer appears in "
                  f"{', '.join(missing)} -- prose changed without the registry")
            problems += len(missing)

    ok = len(numbers) - problems
    print(f"[derive] {ok}/{len(numbers)} registered numbers match their artifact "
          f"and every file that cites them")

    unregistered: set[str] = set()
    for rel in SCAN:
        p = os.path.join(root, rel)
        if not os.path.exists(p):
            continue
        for m in PROSE_NUMBER.finditer(norm(io.open(p, encoding="utf-8").read())):
            v = m.group(1).lstrip("+")
            if v not in registered_displays:
                unregistered.add(v)
    if unregistered:
        print(f"[notice] {len(unregistered)} number(s) in {', '.join(SCAN)} are "
              f"registered nowhere. Not a failure yet; see growth_path in "
              f"{REGISTRY}.")

    if problems:
        print(f"\nFAILED: {problems} problem(s).")
        return 1
    print("\nOK: every registered number is its artifact's own, and still cited where claimed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
