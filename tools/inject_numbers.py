#!/usr/bin/env python3
"""
Write registered numbers into prose, so prose stops hardcoding them.

`check_numbers.py` verifies that a number in prose matches its artifact. That
catches drift after it happens, which is not the same as preventing it: the
number still got typed by a person, and every stale figure this project has had
to correct began as a typed copy.

This closes the loop. A number in markdown is wrapped in an invisible marker
naming its registry key:

    partial rho = <!--n:e4b.antifold.partial_rho_fullcdr-->-0.074<!--/n-->

`--write` replaces the span's text with the value derived from the artifact.
`--check` fails if any span has drifted, which is what CI and the pre-commit hook
run. The markers are HTML comments, so the rendered document is unchanged and the
source stays directly readable and editable -- no template file, no second copy
of the prose.

A key that is not in the registry is an error rather than a silent skip; a marker
pointing nowhere is worse than no marker.

Run:  python lab_notebook/tools/inject_numbers.py [repo-root] --check | --write
Exit: 0 clean, 1 if a span is stale (--check) or a key is unknown.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_numbers import REGISTRY, derive  # noqa: E402

SPAN = re.compile(r"<!--n:([A-Za-z0-9_.\-]+)-->(.*?)<!--/n-->", re.S)

#: Small counts that prose spells out. A marker whose text is a word still has to
#: be derivable, or it is a hardcoded number wearing a marker: the word is
#: generated from the derived digit and checked against it, not trusted.
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
         "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
         "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def prose_form(value: str, wanted: str | None) -> str:
    """The form prose should carry for a derived value.

    Handles the typographic minus and counts spelled as words; anything else is
    returned unchanged. `wanted` is the entry's `display_in_prose`, and it is
    honoured only when it genuinely denotes the same number.
    """
    if wanted is None:
        return value
    if wanted.replace("\u2212", "-") == value:
        return wanted
    try:
        i = int(float(value))
    except ValueError:
        return value
    if 0 <= i < len(WORDS) and wanted.lower() == WORDS[i]:
        return wanted
    return value
#: Files whose spans are managed. Markdown only: a marker in code would be a
#: comment in the wrong language.
MANAGED = ("README.md", os.path.join("docs", "USING_THE_HARNESS.md"))


def process(root: str, rel: str, numbers: dict, write: bool) -> tuple[int, int, list[str]]:
    """Check or rewrite every marked span in one file.

    Parameters
    ----------
    root : str
        Repository root.
    rel : str
        File to process, relative to `root`.
    numbers : dict
        The registry's `numbers` block.
    write : bool
        Rewrite the file when True; only report when False.

    Returns
    -------
    tuple of (int, int, list of str)
        (spans seen, spans changed or stale, problem messages).
    """
    path = os.path.join(root, rel)
    if not os.path.exists(path):
        return 0, 0, []
    text = io.open(path, encoding="utf-8").read()
    problems: list[str] = []
    seen = changed = 0

    def repl(m: "re.Match[str]") -> str:
        nonlocal seen, changed
        seen += 1
        key, shown = m.group(1), m.group(2)
        if key not in numbers:
            problems.append(f"{rel}: marker names {key!r}, which is not in the registry")
            return m.group(0)
        got, err = derive(root, numbers[key])
        if err:
            problems.append(f"{rel}: {key}: {err}")
            return m.group(0)
        got = prose_form(got, numbers[key].get("display_in_prose"))
        if shown != got:
            changed += 1
            if not write:
                problems.append(f"{rel}: {key} shows {shown!r}, artifact gives {got!r}")
        return f"<!--n:{key}-->{got}<!--/n-->"

    new = SPAN.sub(repl, text)
    if write and new != text:
        io.open(path, "w", encoding="utf-8").write(new)
    return seen, changed, problems


def main() -> int:
    """Check or write every managed file's marked spans."""
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    root = argv[0] if argv else PROJECT_ROOT
    write = "--write" in sys.argv
    reg = os.path.join(root, REGISTRY)
    if not os.path.exists(reg):
        print(f"[skip] no {REGISTRY} in this tree")
        return 0
    numbers = json.load(io.open(reg, encoding="utf-8"))["numbers"]

    total = total_changed = 0
    problems: list[str] = []
    for rel in MANAGED:
        seen, changed, probs = process(root, rel, numbers, write)
        total += seen
        total_changed += changed
        problems += probs
        if seen:
            verb = "rewrote" if write else "checked"
            print(f"[{'write' if write else 'check'}] {rel}: {verb} {seen} span(s)"
                  + (f", {changed} updated" if write and changed else ""))

    for p in problems:
        print(f"[error] {p}")
    if problems:
        print(f"\nFAILED: {len(problems)} problem(s)." +
              ("" if write else " Run with --write to update prose from the artifacts."))
        return 1
    print(f"\nOK: {total} managed span(s) match their artifacts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
