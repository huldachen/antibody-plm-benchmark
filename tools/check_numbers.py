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

Check 2 asks whether `display` occurs anywhere in the cited file, which is
sufficient for a distinctive value and vacuous for a common one. `0.011` occurs
three times in the README -- once in the claim and twice by coincidence -- and a
one-digit display like `9` occurs sixty times. For those, `cited_context` pins the
surrounding phrase instead, which is what the two sentence-pin guards absorbed
here used to do. The guard refuses a context that does not itself contain the
derived value, so a context cannot drift away from the number it frames.

An entry whose display is shorter than four characters and which has no
`cited_context` is reported as an unverifiable citation rather than silently
passing.

Why this exists, in one line each: p = 0.995 survived in three places after the
value changed; three different ratios were all written "1.4x" or "1.5x"; a
standard error quoted in a talk existed only in stdout; two mutation-count bases
were quoted against each other; 374 antibodies were trained on and 365
evaluated. One missing abstraction, five symptoms.

Standard library only -- the hook runs guards with bare `python3`, which has no
pandas. That is also why the registry is JSON.

This file is also the way to *read* a number, which matters more than the
checking. A registry that only verifies is a registry you still look numbers up
in by hand -- and hand-copied numbers are how seven downstream documents went
stale on one p-value. So:

    check_numbers.py .                      verify (default)
    check_numbers.py . --get KEY            one number, with its basis and row set
    check_numbers.py . --list               every key, for discovery
    check_numbers.py . --export FILE        resolved snapshot, for other tools
    check_numbers.py . --verify-export FILE the snapshot still matches derivation

`--export` writes the locked copy that anything outside this repository should
read instead of hardcoding: a resume generator, a slide deck, a profile page.
`--verify-export` is what keeps that copy honest, and CI runs it, so the snapshot
cannot drift from the artifacts it claims to summarise.

Run:  python lab_notebook/tools/check_numbers.py [repo-root] [--get KEY | --export FILE]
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


def _is_public_tree(root: str) -> bool:
    """Is this the published tree? Decided by the absence of `lab_notebook/`."""
    return not os.path.isdir(os.path.join(root, "lab_notebook"))

#: Prose uses a typographic minus (U+2212); artifacts and this registry use
#: ASCII. Normalise before any comparison -- the first run of this guard reported
#: three false failures for exactly this reason.
MINUS = "\u2212"


#: Injection markers (see inject_numbers.py). They are invisible in rendered
#: markdown and must be invisible to every prose comparison too -- otherwise a
#: cited_context stops matching the moment its numbers become managed, which is
#: exactly backwards.
MARKER = re.compile(r"<!--/?n:?[A-Za-z0-9_.\-]*-->")


def norm(text: str) -> str:
    """Normalise prose for comparison: markers dropped, ASCII minus, whitespace collapsed.

    Collapsing whitespace matters more than it looks. Markdown wraps, so a
    claim like "standard errors are 0.011-0.027" sits across a line break in the
    source. Without this, a `cited_context` spanning a wrap never matches and
    the guard reports a correct sentence as missing -- which it did, on the first
    run after contexts were introduced.
    """
    return re.sub(r"\s+", " ", MARKER.sub("", text).replace(MINUS, "-"))


#: Prose numbers worth noticing: 3+ significant digits, or a p-value.
PROSE_NUMBER = re.compile(r"(?<![\w.])([+-]?\d+\.\d{2,})(?![\w])")
#: Files whose numbers are in scope for the unregistered notice.
SCAN = ("README.md",)


def _rows(root: str, entry: dict) -> tuple[list[dict], str]:
    """Load and filter the rows an entry points at.

    Supports one artifact or several. `select` matches a column exactly;
    `select_any` matches membership in a list, which is how a range over several
    named comparisons is expressed.

    Parameters
    ----------
    root : str
        Repository root.
    entry : dict
        Registry entry.

    Returns
    -------
    tuple of (list of dict, str)
        (matching rows, error message). Exactly one is non-empty.
    """
    paths = entry.get("artifacts") or [entry["artifact"]]
    rows: list[dict] = []
    for rel in paths:
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            return [], f"artifact missing: {rel}"
        with io.open(path, encoding="utf-8", newline="") as fh:
            rows += list(csv.DictReader(fh))
    for k, v in entry.get("select", {}).items():
        rows = [r for r in rows if str(r.get(k, "")) == v]
    for k, allowed in entry.get("select_any", {}).items():
        rows = [r for r in rows if str(r.get(k, "")) in allowed]
    if not rows:
        return [], f"selector matched no rows: {entry.get('select', {})} " \
                   f"{entry.get('select_any', {})} in {', '.join(paths)}"
    return rows, ""


def derive(root: str, entry: dict) -> tuple[str, str]:
    """Read one registered number out of its artifact.

    Five aggregations, which between them cover everything this project quotes:

    * ``cell`` (default) -- one row, one column. The selector must match exactly
      one row, so a fan-out is an error rather than a silent first-match.
    * ``min`` / ``max`` -- over every matching row, which is how a quoted range
      over several named comparisons is checked.
    * ``ratio_pct`` -- ``100 * a / b`` from two columns of one row, for the
      "6.0% of labels differ" class of claim.
    * ``count`` -- how many rows matched.

    Parameters
    ----------
    root : str
        Repository root.
    entry : dict
        Registry entry with `artifact`/`artifacts`, a selector, `column`,
        `fmt`, and optionally `aggregate`.

    Returns
    -------
    tuple of (str, str)
        (formatted value, error message). Exactly one is non-empty.
    """
    rows, err = _rows(root, entry)
    if err:
        return "", err
    how = entry.get("aggregate", "cell")

    if how == "count":
        return format(float(len(rows)), entry["fmt"]), ""

    if how == "ratio_pct":
        num, den = entry["column"]
        if len(rows) != 1:
            return "", f"ratio_pct needs exactly 1 row, selector matched {len(rows)}"
        try:
            a, b = float(rows[0][num]), float(rows[0][den])
        except (ValueError, KeyError) as exc:
            return "", f"ratio_pct could not read {num}/{den}: {exc}"
        if b == 0:
            return "", f"ratio_pct denominator {den} is zero"
        return format(100.0 * a / b, entry["fmt"]), ""

    col = entry["column"]
    vals: list[float] = []
    for r in rows:
        raw = r.get(col, "")
        if raw in ("", None):
            continue
        try:
            vals.append(float(raw))
        except ValueError:
            return "", f"column {col!r} is not numeric: {raw!r}"
    if not vals:
        return "", f"column {col!r} is empty in every matching row"

    if how == "cell":
        if len(rows) != 1:
            return "", (f"selector matched {len(rows)} rows, expected exactly 1: "
                        f"{entry.get('select', {})} in "
                        f"{', '.join(entry.get('artifacts') or [entry['artifact']])}")
        return format(vals[0], entry["fmt"]), ""
    if how == "min":
        return format(min(vals), entry["fmt"]), ""
    if how == "max":
        return format(max(vals), entry["fmt"]), ""
    return "", f"unknown aggregate {how!r}"


def _resolve_all(root: str, numbers: dict) -> tuple[dict, list[str]]:
    """Derive every registered number. Returns (resolved, errors)."""
    out, errs = {}, []
    for key, entry in sorted(numbers.items()):
        got, err = derive(root, entry)
        if err:
            errs.append(f"{key}: {err}")
            continue
        out[key] = {"value": got,
                    "basis": entry.get("basis", ""),
                    "row_set": entry.get("row_set", ""),
                    "artifact": ", ".join(entry.get("artifacts")
                                          or [entry.get("artifact", "")]),
                    "aggregate": entry.get("aggregate", "cell"),
                    "script": entry.get("script", "")}
    return out, errs


def main() -> int:
    """Check every registered number against its artifact and its citations."""
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    root = argv[0] if argv else PROJECT_ROOT

    def flag(name: str) -> str | None:
        if name not in sys.argv:
            return None
        i = sys.argv.index(name)
        return sys.argv[i + 1] if i + 1 < len(sys.argv) else ""

    reg_early = os.path.join(root, REGISTRY)
    if any(f in sys.argv for f in ("--get", "--list", "--export", "--verify-export")):
        if not os.path.exists(reg_early):
            print(f"[error] no {REGISTRY}")
            return 1
        numbers = json.load(io.open(reg_early, encoding="utf-8"))["numbers"]

        if "--list" in sys.argv:
            for k in sorted(numbers):
                print(f"  {k:46s} {numbers[k]['display']:>10s}  {numbers[k].get('basis','')}")
            return 0

        key = flag("--get")
        if key is not None:
            if key not in numbers:
                near = [k for k in sorted(numbers) if key in k]
                print(f"[error] no entry {key!r}" +
                      (f"; did you mean: {', '.join(near[:5])}" if near else ""))
                return 1
            e = numbers[key]
            # --lock resolves from the published snapshot instead of the CSVs, so
            # a consumer outside this repository -- a CV or slide generator that
            # has fetched numbers.lock.json and nothing else -- can read a value
            # without the artifacts, and so cannot drift by holding its own copy.
            lock = flag("--lock")
            if lock is not None:
                src = lock or os.path.join(root, "docs", "numbers.lock.json")
                if not os.path.exists(src):
                    print(f"[error] no lock file at {src}")
                    return 1
                snap = json.load(io.open(src, encoding="utf-8"))["numbers"]
                if key not in snap:
                    print(f"[error] {key} is registered but absent from {src}; "
                          f"regenerate it with --export")
                    return 1
                got, err = snap[key]["value"], None
            else:
                got, err = derive(root, e)
            if err:
                print(f"[error] {key}: {err}")
                return 1
            print(f"{got}")
            print(f"  basis    : {e.get('basis','-')}")
            print(f"  row set  : {e.get('row_set','-')}")
            print(f"  artifact : {', '.join(e.get('artifacts') or [e.get('artifact','')])}")
            print(f"  produced : {e.get('script','-')}")
            if e.get("note"):
                print(f"  note     : {e['note']}")
            if e.get("superseded"):
                sup = e["superseded"]
                print(f"  WAS      : {sup.get('display')} until {sup.get('until')} "
                      f"-- {sup.get('why','')}")
            return 0

        dest = flag("--export")
        if dest:
            resolved, errs = _resolve_all(root, numbers)
            for e in errs:
                print(f"[error] {e}")
            if errs:
                return 1
            io.open(dest, "w", encoding="utf-8").write(json.dumps(
                {"_comment": ["Resolved snapshot of docs/numbers.json. Generated -- do not "
                              "edit. Anything outside this repository should read this file "
                              "rather than hardcoding a value: a resume generator, a slide "
                              "deck, a profile page. check_numbers.py --verify-export keeps "
                              "it honest and CI runs that, so it cannot drift from the "
                              "artifacts it summarises."],
                 "numbers": resolved}, indent=2, ensure_ascii=False) + "\n")
            print(f"wrote {dest}: {len(resolved)} resolved numbers")
            return 0

        src = flag("--verify-export")
        if src:
            if not os.path.exists(src):
                print(f"[error] no snapshot at {src}; run --export")
                return 1
            committed = json.load(io.open(src, encoding="utf-8"))["numbers"]
            resolved, errs = _resolve_all(root, numbers)
            for e in errs:
                print(f"[error] {e}")
            bad = errs[:]
            for k in sorted(set(committed) | set(resolved)):
                a, b = committed.get(k), resolved.get(k)
                if a is None:
                    bad.append(f"{k}: in the registry, missing from the snapshot")
                elif b is None:
                    bad.append(f"{k}: in the snapshot, missing from the registry")
                elif a.get("value") != b.get("value"):
                    bad.append(f"{k}: snapshot says {a.get('value')}, "
                               f"derivation gives {b.get('value')}")
            for m in bad[len(errs):]:
                print(f"[error] {m}")
            if bad:
                print(f"\nFAILED: snapshot is stale -- re-run --export ({len(bad)} problem(s)).")
                return 1
            print(f"OK: snapshot matches derivation, {len(resolved)} numbers.")
            return 0

    reg_path = os.path.join(root, REGISTRY)
    if not os.path.exists(reg_path):
        print(f"[skip] no {REGISTRY} in this tree")
        return 0
    with io.open(reg_path, encoding="utf-8") as fh:
        registry = json.load(fh)
    numbers = registry.get("numbers", {})

    is_public = _is_public_tree(root)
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

        context = entry.get("cited_context")
        # A count the prose spells out ("nine") cannot contain its own digit, so
        # the entry names the word form and the context is checked against that.
        in_prose = entry.get("display_in_prose", want)
        if context and norm(str(in_prose).lstrip("+")) not in norm(context):
            print(f"[error] {key}: cited_context does not contain {want} -- a "
                  f"context that omits its own number pins nothing")
            problems += 1
            continue
        if not context and len(want.lstrip("+-")) < 4 and entry.get("cited_in"):
            print(f"[error] {key}: display {want!r} is too short for a substring "
                  f"check; add cited_context or drop cited_in")
            problems += 1
            continue

        # Some claims live only in the maintainer's record: the published README
        # was cut to key results, so it does not state the KyDab pool-parity
        # paragraph or the standard-error range at all. Their derivation is still
        # checked in both trees; only the citation is private.
        if entry.get("tree") == "private" and is_public:
            continue

        missing = []
        for rel in entry.get("cited_in", []):
            p = os.path.join(root, rel)
            if not os.path.exists(p):
                continue
            body = norm(io.open(p, encoding="utf-8").read())
            if context:
                if norm(context) not in body:
                    missing.append(f"{rel} (context)")
            elif not any(norm(a.lstrip("+")) in body for a in accept):
                missing.append(rel)
        if missing:
            print(f"[error] {key}: {want} no longer appears in "
                  f"{', '.join(missing)} -- prose changed without the registry")
            problems += len(missing)

    ok = len(numbers) - problems
    print(f"[derive] {ok}/{len(numbers)} registered numbers match their artifact "
          f"and every file that cites them")

    # Values deliberately not registered, each with a stated reason, so the
    # notice below means "nobody has looked at this" rather than "this is fine".
    excluded = {k for k in registry.get("excluded", {}) if not k.startswith("_")}
    unregistered: set[str] = set()
    for rel in SCAN:
        p = os.path.join(root, rel)
        if not os.path.exists(p):
            continue
        for m in PROSE_NUMBER.finditer(norm(io.open(p, encoding="utf-8").read())):
            v = m.group(1).lstrip("+")
            if v not in registered_displays and v not in excluded:
                unregistered.add(v)
    if excluded:
        print(f"[ok] {len(excluded)} value(s) deliberately unregistered, each "
              f"with a stated reason in {REGISTRY} -> excluded")
    if unregistered:
        print(f"[notice] {len(unregistered)} number(s) in {', '.join(SCAN)} are "
              f"neither registered nor explicitly excluded: "
              f"{', '.join(sorted(unregistered)[:12])}"
              f"{' ...' if len(unregistered) > 12 else ''}")

    if problems:
        print(f"\nFAILED: {problems} problem(s).")
        return 1
    print("\nOK: every registered number is its artifact's own, and still cited where claimed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
