# Antibody PLM Benchmark

**An evaluation harness for antibody variant-fitness claims — and the study that
produced it.**

Three 2026 benchmarks reach different conclusions about the same model class.
They are not in error; they measure different quantities. Whether a ranking is
scored against binders or against variants that **beat the parent**, whether
held-out variants are near-duplicates of training ones, and whether a score is
credited for correlating with the number of mutations it carries — each choice
changes which model looks best, and each is usually implicit.

This repository makes those choices explicit and checkable.

```bash
pip install -e .          # the harness: evaluation/ only, no model weights needed
python scripts/make_report.py   # regenerate the complete results report
```

> **The full results are generated, not written.** `scripts/make_report.py` reads
> the committed CSVs in `results/` and emits `REPORT.md` — every table, every
> stratification, every sensitivity check, and the full correction log. It needs
> no raw data, model weights, GPU or scorer dependencies. This README shows only
> the key results; everything else is one command away, derived from the same
> artifacts the maintainer sees.

## What the harness provides

| | |
|---|---|
| **Tiers, separated** | binder retrieval and beat-parent improver retrieval are different tasks and are never merged |
| **Budget-matched precision@K** | reported alongside global correlation, at a K a synthesis round can afford |
| **Distance-aware splits** | with near-duplicate leakage quantified, not assumed away |
| **Mutation-count control** | `partial_spearman`, because a raw correlation with affinity can be an edit-distance artifact |
| **Paired DeLong** | for two correlated AUROCs on the same rows |
| **Claim guards** | seven pre-commit checks pinning every quoted number to its artifact and every dataset to its redistribution terms |

It contains no models and claims no new finding about them. Every phenomenon it
checks for has been reported elsewhere; see `paper/note/applications_note.md`
(private tree) for the citations.

## Key results

Two results carry the rest. Both come from `results/`, and both are re-derived
from their artifacts on every commit by `lab_notebook/tools/check_numbers.py`.

**1 — The positive-set definition reverses the ranking.** Same dataset, same
scores on disk, same metric. Only the definition of a positive changes.

| scorer | binders (n = 420) | near-improvers (n = 42) |
|---|---|---|
| mutation count | 0.634 [0.602–0.667] | 0.723 [0.652–0.790] |
| AbLang | 0.565 [0.531–0.599] | 0.449 [0.373–0.529] |

The counter holds — its intervals overlap, so the claim is that it does not
degrade. Every PLM falls; AbLang lands at or below chance. Not a claim that one
model is better: both numbers for each scorer are correct. A claim about what a
reported AUROC means.

**2 — Supervision fixes improver ranking; the pretrained model contributes
none of it.** Cross-fitted on 1,238 unique CDR-H3, near-improver tier:

| scorer | near-improver AUROC |
|---|---|
| ESM-2-650M + LoRA | 0.900 |
| logistic regression, 260 one-hot features | 0.898 |
| mutation count | 0.727 |

LoRA vs one-hot: **Δ = +0.0015, se = 0.017, p = 0.932** (paired DeLong, identical
folds). Against mutation count: Δ = +0.173, p = 1.1×10⁻⁶.

**And a published structural correlation does not survive its own control.**
AntiFold on the trastuzumab–HER2 crystal correlates with affinity at ρ = +0.135
(p = 0.0056) — and at partial ρ = −0.074 (p = 0.13, n.s.) once full-CDR mutation
count is controlled, on a basis where the score itself tracks mutation count at
ρ = −0.708.

Everything else — the zero-shot arms, the distance-stratified analysis, the KyDab
generalisation check, the pool-parity audit, and every interval and caveat — is in
the generated report.

## Reproducing this

```bash
conda env create -f environment.yml
conda activate plm
pip install -e .
python scripts/make_report.py
```

The report is built from committed computed columns, so it runs on a clean clone.
Re-running the models themselves additionally needs the source datasets (below)
and, for the fine-tuning arm, a GPU.

### Data — not redistributed

Source datasets (Absci HER2 SPR Kd, Mason 2021 FACS, KyDab) are **not** included.
Tables in `results/` carry computed columns only (sequences, mutation counts,
model scores); measured values are stripped. Download from the original sources
(`data/raw/README.md`) and restore with `scripts/merge_fitness.py <absci|mason|kydab>
--raw <path>`. Model weights, PLM embeddings and the 1N8Z crystal are fetched by
the code, not committed.

## Repository layout

49 Python files, 43 committed result tables, 5 figures. Every script and
module is documented in `docs/CODEMAP.md`, with its inputs, outputs and role.

```
run_benchmark.py          score every model over a dataset -> results/<ds>/<ds>_all_scored.csv
reevaluate.py             recompute the metric suite from those scores (no model re-run)
environment.yml           analysis env (numpy/scipy/sklearn/torch/transformers)
environment_antifold.yml  structure env — isolated, its pins conflict with the above
pyproject.toml            installable harness — packages evaluation/ only
LICENSE                   MIT (code and computed outputs only)
CITATION.cff              cite the archived release, not the branch

models/         5  zero-shot scorers: BLOSUM62, ESM-2, AbLang, AntiBERTy
evaluation/     9  metric libraries — improver retrieval, low-N protocol, DeLong,
                   partial Spearman, IMGT stratification, results-path resolver,
                   CDR utilities (two mutation-count bases, CDR-H3 validation)
experiments/   26  drivers — e1* zero-shot · e2* few-shot + leakage · e4* structure,
                   e5b collapse sensitivity, kydab_eval + its audits, embeddings
structures/     3  AntiFold fixed-backbone scoring on the 1N8Z crystal
training/      15  LoRA fine-tuning, the leak-check / baseline comparison, a contract
                   test, and checkpoints/ (run config + logs only, never weights)
scripts/        3  merge_fitness.py — restore stripped measured values;
                   strip_kydab_sequences.py — key KyDab rows by hash;
                   make_report.py — regenerate the full results report
data/           5  download + process Mason / Absci / KyDab (raw data not shipped),
                   provenance.json — what may be republished per dataset
results/       58  computed scores + derived metrics, grouped by dataset
figures/        8  F1–F5, their two generators, and a caption index
docs/           5  CODEMAP.md (every script) · validation_checklist.md (every claim)
                   numbers.json (every quoted number → its artifact)
                   corrections.md (every number this project got wrong)
```

The `e1/e2/e4` prefixes are experiment IDs: they tie each script to the result
table it writes (`absci_e2g_dist_stratified.csv`) and to the figure it feeds, so a
number can be traced back to the code that produced it in one step.

## Status

**Paused as a research project, 2026-12-14.** A full-text literature audit on 2026-12-14 found that three of this project's four novelty claims had been published elsewhere — two of them by papers already in its own reference list. The results stand; the claim to priority does not. Work continues on the harness and guards, which nothing scooped, and the open research questions below are recorded rather than queued.

See `docs/corrections.md` for what has been corrected, and the generated report for the complete record.

## Limitations

- **One parent.** The combinatorial arms are a single target (trastuzumab / HER2).
  KyDab adds four antigens, but it is not a mutant library — no parent, variable
  CDR-H3 length — so findings 1–3 cannot be tested there at all.
- **Small positive sets.** The strict improver tier is n = 5, reported with its
  interval and too small to carry a claim; the headline rests on the n = 42 tier.
- **Fine-tuning is one configuration**, not a hyperparameter search: LoRA r = 8,
  lr = 1e-4, 5 epochs, last-epoch weights. A better-tuned fine-tune might close
  the gap — it would still have to beat 200–260 binary features to matter.
- **Absci's test split is small** (n = 124), so its comparisons cannot resolve
  differences below roughly 0.05 AUROC. Mason carries the powered version.
- **The structure arm is fixed-backbone only** (one crystal, PDB 1N8Z).
- **Zero-shot PLM scores model CDR-H3 variation only.** HCDR1/2 variation (20% of
  variants, 0% of improvers) is unmodelled; conclusions were re-verified on the
  exactly-scored subset.

Full log in `docs/validation_checklist.md`.

## License

Code and computed outputs: **MIT** — see `LICENSE`.

The grant stops there. It does not cover the third-party datasets this work is
evaluated against (Absci HER2 SPR, Mason 2021, KyDab) or the model weights
(ESM-2, AbLang, AntiBERTy, AntiFold). None of their measured values are
redistributed here; `data/raw/README.md` names each source and how to restore
the measurements locally.
