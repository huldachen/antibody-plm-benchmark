#!/usr/bin/env python3
"""
Assert every runnable script can import the project's own packages.

A script run as ``python experiments/foo.py`` gets *its own directory* on
``sys.path``, not the repository root, so ``from evaluation.paths import ...``
fails unless the file inserts the root first. The results-migration placed those
imports beside the third-party ones -- above the ``sys.path.insert`` -- which left
four documented scripts raising ModuleNotFoundError when run exactly as the docs
say, including the generator for the F5 hero figure. Nothing caught it: the files
still *parse*, so a compile check passes, and the breakage only shows on
execution, which CI does not do for scripts needing data or weights.

This is a static check by design -- it never imports anything. That keeps it
env-independent: ``structures/score_antifold_*.py`` legitimately cannot import
``antifold`` in the analysis env, and an execution-based check would either fail
spuriously there or need an exception list that rots.

Rule 1, applied only to files with a ``__main__`` block (libraries are imported
by their caller and correctly have no path setup):

    if the file imports a first-party package, a sys.path.insert must appear
    textually before that import

Rule 2, applied to every tracked ``*.py``: a first-party module it imports must
exist as a tracked file **in the tree being checked**. Rule 1 passed on the
public tree for a month while ``experiments/e5_finetune_improver.py`` imported
``evaluation.cdr``, which had been created in the private tree and never
promoted -- so the script behind the headline fine-tuning number raised
ModuleNotFoundError for anyone who cloned the public repository. Path setup was
immaculate; the module simply was not there. A promotion checklist did not catch
it and could not: the import is correct in the tree where it was written.

Run:  python lab_notebook/tools/check_script_imports.py
Exit: 0 clean, 1 if any runnable script would fail at import time.
"""

from __future__ import annotations

import ast
import io
import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIRST_PARTY = ("evaluation", "models", "experiments", "training", "structures", "figures")


def _git(root: str, *args: str) -> str:
    """Run git in `root`, ignoring any inherited GIT_* environment.

    Git hooks export GIT_DIR and GIT_INDEX_FILE, and those override `-C`. A tool
    asked about one repository would then read another's index -- which is how a
    private project-instructions file first appeared in a listing of the public
    tree.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.check_output(["git", "-C", root, *args], text=True, env=env)

def offenders(root: str) -> list[tuple[str, str]]:
    """Return (path, first-party module) for every runnable script missing path setup.

    Parameters
    ----------
    root : str
        Repository root to scan; its tracked ``*.py`` files are checked.

    Returns
    -------
    list of tuple
        One entry per offending script.
    """
    files = _git(root, "ls-files", "*.py").split()
    bad: list[tuple[str, str]] = []
    for rel in files:
        path = os.path.join(root, rel)
        try:
            src = io.open(path, encoding="utf-8").read()
        except OSError:
            continue
        if "__main__" not in src:
            continue                      # library: its importer sets the path
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue                      # a compile check covers this
        lines = src.splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if node.module.split(".")[0] not in FIRST_PARTY:
                continue
            before = "\n".join(lines[: node.lineno - 1])
            if "sys.path.insert" not in before:
                bad.append((rel, node.module))
                break
    return bad


def missing_modules(root: str) -> list[tuple[str, str]]:
    """Return (path, module) for first-party imports absent from this tree.

    Parameters
    ----------
    root : str
        Repository root to scan.

    Returns
    -------
    list of tuple
        One entry per unresolvable first-party import.
    """
    files = _git(root, "ls-files", "*.py").split()
    available: set[str] = set()
    for rel in files:
        mod = rel[:-3].replace(os.sep, ".").replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod[: -len(".__init__")]
        available.add(mod)

    bad: list[tuple[str, str]] = []
    for rel in files:
        try:
            src = io.open(os.path.join(root, rel), encoding="utf-8").read()
        except OSError:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            for mod in mods:
                if mod.split(".")[0] not in FIRST_PARTY:
                    continue
                if mod in available or any(a.startswith(mod + ".") for a in available):
                    continue
                if (rel, mod) not in bad:
                    bad.append((rel, mod))
    return bad


def main() -> int:
    """Scan the repository and report any script that would fail at import."""
    root = sys.argv[1] if len(sys.argv) > 1 else PROJECT_ROOT
    gone = missing_modules(root)
    if gone:
        print(f"{len(gone)} first-party import(s) name a module this tree does "
              f"not track -- they will raise ModuleNotFoundError here:")
        for rel, mod in gone:
            print(f"  {rel}: imports {mod}")
        print("\n  Most likely an un-promoted file: it exists in the tree where "
              "the import was written.")
        return 1
    bad = offenders(root)
    if bad:
        print(f"FAIL: {len(bad)} runnable script(s) import a project package "
              f"before extending sys.path:\n")
        for rel, mod in bad:
            print(f"  {rel}  (imports {mod})")
        print("\nMove the import below `sys.path.insert(0, PROJECT_ROOT)`.")
        return 1
    print(f"OK: every runnable script in {os.path.basename(root)} sets sys.path "
          f"before its first project import.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
