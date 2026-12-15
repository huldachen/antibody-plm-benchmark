#!/usr/bin/env python3
"""
Block a commit that would publish source measurements or identity.

Runs on STAGED content, which is the only thing a commit actually records --
checking the working tree would miss a partially staged file and would nag about
edits that are not being committed.

This is the DEC-012 promotion gate, automated. Until now it was a checklist I ran
by hand, and it failed in the way checklists do: a bulk `cp` of `results/` once
pulled unstripped Kd and FACS labels into the public tree, and a promote once
re-published the maintainer's real name months after it had been scrubbed from
the public copy alone.

Checks (public tree only, except identity, which applies to both):
  1. no staged CSV carries a source-measurement column
  2. no staged text carries the work email, work domain, or the real name
  3. no staged text carries an absolute home-directory path
  4. no staged text carries an assistant/agent tell

The forbidden identity strings are READ FROM GIT CONFIG at runtime, never written
here: this file is itself published, and a checker that hard-codes the name it
forbids would leak exactly what it exists to prevent.

Run:  python tools/check_public_safety.py [repo_root] [--all]
Exit: 0 clean, 1 a staged change would leak, 2 bad usage.
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys

# Column names that are SOURCE MEASUREMENTS (third-party data we may not
# redistribute). Deliberately excludes a bare "count": results/absci_e2g_*.csv
# has a legitimate `count` column holding the number of seeds, and a check that
# cries wolf on it would be switched off within a week.
MEASUREMENT = re.compile(
    r"(^|,)\s*(kd|kd_nm|neg_log_kd|logenrichment|log_enrichment|agclass|binder|"
    r"read_count|reads|n_reads|y_true|label|labels)\s*(,|$)", re.I)
# KyDab sequences may not be redistributed. Its platform Terms are a binding
# agreement with Kymab, not CC-BY: the licence covers downloading one copy (4.2)
# and forbids disclosing the Data to third parties (4.5, 5.2). Publishing
# *results* is explicitly allowed (7.1), because Derivative Work is defined as
# output the Data cannot be recovered from (1.1(i)) -- a verbatim heavy chain
# fails that test. The measurement check below never looked at sequences, so 837
# heavy chains and 1,480 CDR-H3 shipped publicly before 2026-12-14. Absci and
# Mason sequences are fine: both are published datasets carrying their own
# sequence data, which is why this rule is scoped to results/kydab/ only.
KYDAB_DIR = os.path.join("results", "kydab")
AA_RUN = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY*X]{8,}$")

# A full antibody heavy chain, anywhere in any public text file. The CSV rule
# above only inspects results/kydab/, so a sequence reaching a JSON, a markdown
# file or a docstring passed it -- which happened twice on 2026-12-15: two KyDab
# CDR-H3 in a doctest, and two heavy chains written into docs/numbers.json by an
# over-eager registration pass. Both were caught by other means, which is luck
# rather than a control.
#
# Threshold 25 because the datasets that MAY ship are short: Absci HCDR3 is 13
# residues and Mason AASeq is 10, so neither can trip this, while a KyDab heavy
# chain is ~120.
LONG_CHAIN = re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY]{25,}\b")

#: Sequences that may appear in public files because they are not dataset
#: records. Trastuzumab is an approved therapeutic whose variable domain is
#: published in its own patents, in DrugBank and IMGT, and in the Mason and Absci
#: papers themselves; it is the parent scaffold these scorers need in order to
#: place a CDR-H3 variant in context, not a measurement anyone licensed to us.
#: A hit is allowed only if it is part of one of these -- which also covers the
#: same domain line-wrapped across a comment -- so anything else still fails.
PUBLISHED_SCAFFOLDS = {
    "trastuzumab VH": (
        "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKG"
        "RFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
    ),
}


def _is_published_scaffold(seq: str) -> str | None:
    """Return the scaffold's name when ``seq`` is part of one, else ``None``."""
    for name, full in PUBLISHED_SCAFFOLDS.items():
        if seq in full:
            return name
    return None

#: Assistant and agent names that must not appear in published files. The words
#: are assembled from fragments rather than written out, and the home-directory
#: prefixes likewise: this file is scanned by its own rules, so a pattern spelled
#: in full would make the guard report itself on every run. The alternative --
#: exempting the file that defines the rules -- is a hole in exactly the place a
#: hole is least affordable. Adjacent string literals are joined at compile time,
#: so the pattern is the same one; only the source text differs.
_TELL_WORDS = ("cl" "aude", "anthro" "pic", "cop" "ilot", "chat" "gpt", "open" "ai")
AGENT_TELL = re.compile(r"\b(" + "|".join(_TELL_WORDS) + r")\b", re.I)
ABS_PATH = re.compile("/" + "Users" + "/|/" + "home" + "/[a-z]")
TEXT_SUFFIX = (".py", ".md", ".txt", ".yml", ".yaml", ".csv", ".json", ".sh", ".cfg", ".toml")


def _git(root: str, *args: str) -> str:
    """Run git in `root`, ignoring any inherited GIT_* environment.

    Git hooks export GIT_DIR and GIT_INDEX_FILE, and those override `-C`. A tool
    asked about one repository would then read another's index -- which is how a
    the private agent-instruction file first appeared in a listing of the
    public tree.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.check_output(["git", "-C", root, *args], text=True, env=env)

def staged_files(root: str) -> list[str]:
    """Paths added/copied/modified in the index."""
    out = _git(root, "diff", "--cached", "--name-only", "--diff-filter=ACM")
    return [p for p in out.split("\n") if p]


def staged_text(root: str, path: str) -> str | None:
    """Staged contents of one file, or None if it is binary/unreadable."""
    try:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        blob = subprocess.check_output(["git", "-C", root, "show", f":{path}"], env=env)
    except subprocess.CalledProcessError:
        return None
    try:
        return blob.decode("utf-8")
    except UnicodeDecodeError:
        return None


def forbidden_identity(is_public: bool) -> list[tuple[str, str]]:
    """(needle, why) pairs, taken from git config rather than hard-coded.

    Two tiers, because the project rule and the publication risk are not the same
    thing. The real name and the full work ADDRESS are forbidden everywhere --
    that is the agent-instruction file, and it applies to the private tree too.
    The bare corporate
    DOMAIN is forbidden only in the public tree: in the private lab notebook it
    is documentation, the subject of the incident DEC-012 records, and a rule
    that outlawed it there would force retro-editing dated entries to satisfy a
    checker, which is the wrong way round.

    Needles are read at runtime and the domain is assembled from two pieces, so
    this file never contains what it forbids -- it tripped its own check on the
    first run otherwise.
    """
    out: list[tuple[str, str]] = []
    if is_public:
        out.append(("crl" + ".com", "work email domain"))
    allowed = {"huldachen", "huldachen@users.noreply.github.com"}
    for key, why in (("user.name", "real name"), ("user.email", "work email")):
        try:
            v = subprocess.check_output(["git", "config", "--global", key],
                                        text=True).strip()
        except subprocess.CalledProcessError:
            continue
        if v and v.lower() not in allowed:
            out.append((v, why))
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


def tracked_files(root: str) -> list[str]:
    """Every tracked path in the tree, for a whole-tree sweep.

    Parameters
    ----------
    root : str
        Repository root.

    Returns
    -------
    list of str
        Repository-relative paths.
    """
    out = subprocess.run(["git", "-C", root, "ls-files"],
                         capture_output=True, text=True)
    return [p for p in out.stdout.split("\n") if p]


def main() -> int:
    """Scan staged content and refuse the commit if anything would leak."""
    root = sys.argv[1] if len(sys.argv) > 1 else subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], text=True).strip()
    is_public = _is_public_tree(root)
    # Staged content is what a commit is about, so that is the default. But a
    # guard that inspects only staged files reports "clean" when nothing is
    # staged, which reads as "I checked and found nothing" rather than "I had
    # nothing to check" -- and every ad-hoc run of this guard outside a commit
    # was therefore worth nothing. --all sweeps every tracked file instead, which
    # is how the trastuzumab copy in ablang_scorer.py was found: staging never
    # surfaced it.
    sweep_all = "--all" in sys.argv
    files = tracked_files(root) if sweep_all else staged_files(root)
    problems: list[str] = []
    identity = forbidden_identity(is_public)

    for path in files:
        if not path.endswith(TEXT_SUFFIX):
            continue
        if sweep_all:
            try:
                text = io.open(os.path.join(root, path), encoding="utf-8").read()
            except (OSError, UnicodeDecodeError):
                continue
        else:
            text = staged_text(root, path)
        if text is None:
            continue

        if is_public and path.endswith(".csv"):
            header = text.split("\n", 1)[0]
            m = MEASUREMENT.search(header)
            if m:
                problems.append(f"{path}: source-measurement column "
                                f"'{m.group(2)}' in a public CSV")
            if path.startswith(KYDAB_DIR):
                cols = header.split(",")
                body = text.split("\n")[1:201]
                for idx, col in enumerate(cols):
                    vals = [r.split(",")[idx] for r in body
                            if r.count(",") >= len(cols) - 1 and r.strip()]
                    if not vals:
                        continue
                    hits = sum(1 for v in vals if AA_RUN.match(v.strip()))
                    if hits > len(vals) * 0.5:
                        problems.append(
                            f"{path}: column '{col}' holds KyDab sequence; "
                            f"Kymab's terms forbid redistributing it -- run "
                            f"scripts/strip_kydab_sequences.py")

        if is_public:
            for m in LONG_CHAIN.finditer(text):
                if _is_published_scaffold(m.group(0)):
                    continue
                problems.append(
                    f"{path}: a {len(m.group(0))}-residue sequence "
                    f"({m.group(0)[:18]}...) in a public file; only Absci and "
                    f"Mason sequences may be published and both are under 15 "
                    f"residues")

        for needle, why in identity:
            if needle and needle in text:
                problems.append(f"{path}: contains the {why}")

        if is_public:
            if ABS_PATH.search(text):
                problems.append(f"{path}: absolute home-directory path")
            m = AGENT_TELL.search(text)
            if m:
                problems.append(f"{path}: assistant/agent tell '{m.group(0)}'")

    scope = "public" if is_public else "private"
    kind = "tracked" if sweep_all else "staged"
    if problems:
        print(f"[safety] {len(files)} {kind} file(s) in the {scope} tree — "
              f"{len(problems)} problem(s):")
        for p in problems:
            print(f"    {p}")
        return 1
    if not files and not sweep_all:
        print(f"[safety] nothing staged in the {scope} tree, so nothing was "
              f"checked. Use --all to sweep every tracked file.")
        return 0
    print(f"[safety] {len(files)} {kind} file(s) in the {scope} tree; clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
