# Antibody PLM Benchmark

**An evaluation harness for antibody variant-fitness claims — and the study that
produced it.**

Three 2026 benchmarks reach different conclusions about the same class of
antibody models. They are not in error; they measure different things. Whether a
ranking is scored against binders or against variants that **beat the parent**,
whether held-out variants are near-duplicates of training ones, and whether a
score is credited for tracking the number of mutations it carries — each choice
changes which model looks best, and each is usually left implicit.

This repository makes those choices explicit, and checks them.

## Start here

**→ I want to evaluate my own model.** Read
**[docs/USING_THE_HARNESS.md](docs/USING_THE_HARNESS.md)**. It covers install,
the data shape expected, a runnable example, and the four choices the harness
makes you state — positive set, budget, control variable, split. Then:

```bash
pip install -e .        # evaluation/ only — no model weights, no GPU
```

**→ I want to see what the study found.** The key results are below; the complete
record regenerates in one command:

```bash
python scripts/make_report.py     # writes REPORT.md: every table, interval, caveat
```

The report is built from the committed CSVs in `results/`, so a clean clone
reproduces exactly what the maintainer sees. No raw data, model weights, GPU or
scorer dependencies required.

**→ I want to see how it is kept honest.** Run the checks yourself:

```bash
python tools/check_numbers.py .          # every registered number re-derives from its artifact
python tools/check_data_provenance.py .  # no dataset publishes what it declared it would not
python tools/check_script_imports.py .   # every first-party import resolves in this tree
```

These run in CI on every push and are standard-library only, so they need no
environment.

**Reading a number, rather than checking one.** The point of the registry is to
be the place numbers come *from*, so nothing downstream has to copy them:

```bash
python tools/check_numbers.py . --list                  # every key
python tools/check_numbers.py . --get e5.lora_vs_onehot.delta
```

which answers with the value, the basis it was computed on, the row set, the
artifact, and — when a number has moved — what it used to be and why.

The key results below go one step further and are **not hardcoded**: each is
wrapped in an invisible marker naming its registry key, and
`python tools/inject_numbers.py . --write` rewrites them from the artifacts. CI
runs `--check`, so a stale figure in a sentence fails the build instead of being
found by a reader. The markers are HTML comments, so what you read is unchanged. Anything
outside this repository should read
[`docs/numbers.lock.json`](docs/numbers.lock.json), a resolved snapshot of all of
them, instead of hardcoding a value. CI re-derives it on every push, so the
snapshot cannot drift from the artifacts. [`docs/numbers.json`](docs/numbers.json) maps each published
number to the CSV and row it came from; [`data/provenance.json`](data/provenance.json)
records what may be republished per dataset.

Two further checks run from the maintainer's private tree, because they compare
this repository against an unpublished record — claim parity, promotion-time
safety, and two prose-to-artifact pins. They are described in
[`docs/CODEMAP.md`](docs/CODEMAP.md) §3 and you cannot reproduce them from a
clone; the three above are the three whose results you can.
[`docs/corrections.md`](docs/corrections.md) is the unabridged log of everything
this project got wrong and fixed.

## What you can do with this repository

| | |
|---|---|
| **Evaluate your own scores** | separate binder retrieval from beat-parent improver retrieval, report budget-matched precision@K, control for mutation count, compare two correlated AUROCs with a paired DeLong test |
| **Audit a published claim** | re-derive any number here from its artifact, or check whether a correlation survives the mutation-count control |
| **Reproduce the study** | regenerate the full report from committed results, or re-run the models from source data (see Reproducing, below) |
| **Lift the integrity tooling** | the number registry and the provenance guard are standard-library only and project-agnostic |

The harness contains no models and claims no new finding about them. Every
phenomenon it checks for has been reported elsewhere; it exists to make the
checking routine.

## Key results

Both come from `results/`, and both are re-derived on every commit from the CSV
and row recorded in [`docs/numbers.json`](docs/numbers.json). Five of the seven
checks ship in [`tools/`](tools/) and run here in CI, so you can reproduce that
yourself from a clone; the other three compare this tree against an unpublished
record and are described in [`docs/CODEMAP.md`](docs/CODEMAP.md) §3.

**1 — The positive-set definition reverses the ranking.** Same dataset, same
scores on disk, same metric. Only the definition of a positive changes.

| scorer | binders (n = 420) | near-improvers (n = 42) |
|---|---|---|
| mutation count | <!--n:e1c.mutcount.binders_auroc-->0.634<!--/n--> [<!--n:e1c.mutcount.binders_lo-->0.602<!--/n-->–<!--n:e1c.mutcount.binders_hi-->0.667<!--/n-->] | <!--n:e1c.mutcount.near_auroc-->0.723<!--/n--> [<!--n:e1c.mutcount.near_lo-->0.652<!--/n-->–<!--n:e1c.mutcount.near_hi-->0.790<!--/n-->] |
| AbLang | <!--n:e1c.ablang.binders_auroc-->0.565<!--/n--> [<!--n:e1c.ablang.binders_lo-->0.531<!--/n-->–<!--n:e1c.ablang.binders_hi-->0.599<!--/n-->] | <!--n:e1c.ablang.near_auroc-->0.449<!--/n--> [<!--n:e1c.ablang.near_lo-->0.373<!--/n-->–<!--n:e1c.ablang.near_hi-->0.529<!--/n-->] |

The counter holds — its intervals overlap, so the claim is that it does not
degrade. Every protein language model falls; AbLang lands at or below chance.
This is not a claim that one model is better: both numbers for each scorer are
correct. It is a claim about what a reported AUROC means.

**2 — Supervision fixes improver ranking; the pretrained model contributes none
of it.** Cross-fitted on 1,238 unique CDR-H3, near-improver tier:

| scorer | near-improver AUROC |
|---|---|
| ESM-2-650M + LoRA | <!--n:e5.lora.near_auroc-->0.900<!--/n--> |
| logistic regression, 260 one-hot features | <!--n:e5.onehot.near_auroc-->0.898<!--/n--> |
| mutation count | <!--n:e5.mutcount.near_auroc-->0.727<!--/n--> |

LoRA vs one-hot: **Δ = <!--n:e5.lora_vs_onehot.delta-->+0.0015<!--/n-->, se = <!--n:e5.lora_vs_onehot.se-->0.017<!--/n-->, p = <!--n:e5.lora_vs_onehot.p-->0.932<!--/n-->** (paired DeLong, identical
folds). Against mutation count: Δ = <!--n:e5.lora_vs_mutcount.delta-->+0.173<!--/n-->, p = 1.1×10⁻⁶.

**And a published structural correlation does not survive its own control.**
AntiFold on the trastuzumab–HER2 crystal correlates with measured affinity at
ρ = <!--n:e4b.antifold.raw_rho-->+0.135<!--/n--> (p = <!--n:e4b.antifold.raw_p-->0.0056<!--/n-->) — and at partial ρ = <!--n:e4b.antifold.partial_rho_fullcdr-->−0.074<!--/n--> (p = <!--n:e4b.antifold.partial_p_fullcdr-->0.13<!--/n-->, n.s.) once
full-CDR mutation count is controlled, on a basis where the score itself tracks
mutation count at ρ = −0.708.

Everything else — the zero-shot arms, the distance-stratified analysis, the KyDab
generalisation check and the pool-parity audit — is in the generated report.

## Reproducing this

```bash
conda env create -f environment.yml
conda activate plm
pip install -e .
python scripts/make_report.py
```

That runs on a clean clone. Re-running the models themselves additionally needs
the source datasets (below) and, for the fine-tuning arm, a GPU.

### Data — not redistributed

Source datasets (Absci HER2 SPR Kd, Mason 2021 FACS, KyDab) are **not** included.
Tables in `results/` carry computed columns only (sequences, mutation counts,
model scores); measured values are stripped. Download from the original sources
(`data/raw/README.md`) and restore with `scripts/merge_fitness.py <absci|mason|kydab>
--raw <path>`. Model weights, PLM embeddings and the 1N8Z crystal are fetched by
the code, not committed.

## Repository layout

Grouped by what you would touch, not by how many files are in each place.

```
antibody-plm-benchmark/
│
├── evaluation/              THE HARNESS — pip install -e . and import from here
│   ├── improver_metrics.py    beat-parent tiers, budget-matched P@K / Recall@K
│   ├── metrics.py             Spearman · AUROC · AUPRC · partial_spearman
│   ├── delong.py              paired DeLong for two correlated AUCs
│   ├── cdr.py                 CDR-H3 validation, the two mutation-count bases
│   ├── lowN_protocol.py       low-label-budget splits, learning curves
│   ├── stratify.py            IMGT position classes (exported, off-study-path)
│   └── paths.py               results-path resolution (internal)
│
├── scripts/                 ENTRY POINTS
│   ├── make_report.py         regenerate REPORT.md from results/  ← start here
│   ├── merge_fitness.py       restore measured values you downloaded yourself
│   └── strip_kydab_sequences.py  key KyDab rows by hash before promotion
│
├── results/                 THE DURABLE ARTIFACT — computed columns only
│   ├── absci/                 HER2 SPR combinatorial CDR-H3 library
│   ├── mason/                 trastuzumab FACS binder/non-binder library
│   └── kydab/                 four-antigen natural-repertoire panel
│
├── tools/                   CHECKS THAT RUN IN CI — stdlib only, run them yourself
│   ├── check_numbers.py       every registered number re-derives from its artifact
│   ├── check_data_provenance.py  no dataset publishes what it declared it would not
│   └── check_script_imports.py   every first-party import resolves in this tree
│
├── .github/workflows/       CI: the three checks above, on every push
│
├── docs/                    DOCUMENTATION
│   ├── USING_THE_HARNESS.md   how to run it on your own model  ← start here
│   ├── CODEMAP.md             every file, tool first then study
│   ├── numbers.json           each published number → its artifact and row
│   ├── numbers.lock.json      resolved snapshot — read this, don't hardcode
│   ├── corrections.md         everything this project got wrong, unabridged
│   ├── GLOSSARY.md            terms, and the traps behind them
│   └── validation_checklist.md  one skeptical question per robustness check
│
├── experiments/             THE STUDY — e1* zero-shot · e2* few-shot + leakage
│                              e4* structure · e5*/e6 fine-tuning · kydab_*
├── training/                LoRA fine-tuning and leak checks (needs a GPU)
├── structures/              AntiFold on the 1N8Z crystal (isolated env)
├── models/                  zero-shot scorers: BLOSUM62, ESM-2, AbLang, AntiBERTy
├── figures/                 F1–F5 and their generators
└── data/                    download + process scripts, provenance.json
                               raw datasets are NOT shipped — see data/raw/README.md

run_benchmark.py             score a dataset with every zero-shot model
reevaluate.py                recompute the metric suite on committed scores
pyproject.toml               packages evaluation/ only
environment.yml              analysis env · environment_antifold.yml  structure env
ruff.toml                    lint rules · see the file for the two local choices
CITATION.cff                 cite the archived release, not the branch
LICENSE                      MIT — code and computed outputs
```

File counts are deliberately not listed here. They went stale on four separate
promotions in one day and tell a reader nothing they want to know; `docs/CODEMAP.md`
names every file and what it writes.

## Status

**Paused as a research project, 2026-12-14.** A full-text literature audit found that three of this project's four novelty claims had been published elsewhere — two of them by papers already in its own reference list. The results stand; the claim to priority does not. Work continues on the harness and the guards, which nothing scooped.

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
