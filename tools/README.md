# Checks

Five checks that run on this repository in CI, and that you can run yourself:

```bash
python tools/check_numbers.py .           # every registered number re-derives from its artifact
python tools/check_data_provenance.py .   # no dataset publishes what it declared it would not
python tools/check_script_imports.py .    # every first-party import names a module in this tree
python tools/inject_numbers.py . --check   # no number in the prose was typed by hand
python tools/check_public_safety.py . --all  # no leaked data, identity or agent tell
```

They are standard-library only — no project environment, no pandas — so CI needs
nothing but a Python interpreter.

**What they do not cover.** Two further checks run from the maintainer's private
working tree: public/private claim parity, and a meta-check that seeds a known
violation per rule and requires each guard to catch it. Both compare the
published tree against an unpublished record and cannot be reproduced here. Those are described in `docs/CODEMAP.md` §3. There were four
until 2026-12-15, when two single-sentence pins were absorbed into
`check_numbers.py` — `docs/numbers.json` now expresses what they checked, via
`cited_context` and min/max aggregation over several artifacts. The five here are the ones whose result a reader can
reproduce from a clone, which is why these are the five that ship.

**Tree classification.** `check_data_provenance.py` and the private safety check
decide whether a tree is the published one by the absence of `lab_notebook/`,
not by directory name. The original heuristic was a `.github` suffix, true of the
maintainer's working copy and of no clone — so in CI the guard called the
published artifact private and skipped every redistribution rule while printing
OK. Pass `--public` or `--private` to override.
