# Code map

This repository is **an evaluation harness plus the study that produced it**.
The two have different readers, so they are separated here: §1–§3 are the tool,
§4 onward is the study. If you came to evaluate your own model you want §1 and
`USING_THE_HARNESS.md`, and nothing below §3.

**Legend** — ▶ default path · ✓ robustness check · ⟲ regenerate-from-scratch ·
🔒 pre-commit guard, lives in `lab_notebook/tools/` which is **not promoted to
the public tree**; listed here because it is part of how the numbers are kept
honest, not because it ships
(needs model weights / GPU) · ⊘ superseded, kept as record · 📦 library (imported).

---

# Part I — the tool

## 1. The harness — `evaluation/` 📦

Installable (`pip install -e .`), no model weights or GPU required. These are the
names `from evaluation import ...` gives you; see
[`USING_THE_HARNESS.md`](USING_THE_HARNESS.md) for how to use them and which
choices they make you state.

| Module | Public API | What it is for |
|---|---|---|
| `improver_metrics.py` | `improver_mask`, `near_improver_mask`, `improver_retrieval_at_k`, `beat_parent_enrichment`, `evaluate_improver_retrieval`, `random_baseline_metrics` | The distinction the harness exists to enforce: beat-parent improver retrieval as a task separate from binder classification. Tie-corrected (midrank) enrichment, budget-matched P@K / Recall@K, fold-improvement. |
| `metrics.py` | `spearman_correlation`, `partial_spearman`, `auc_roc`, `auprc`, `best_f1`, `kendall_tau`, `precision_at_k`, `precision_at_k_beat_reference` | General metric suite, plus `partial_spearman` — the statistic behind every "does the signal survive controlling for mutation count?" claim. |
| `delong.py` | `delong_test` | Paired DeLong for two **correlated** ROC AUCs on the same rows. Per-model bootstrap CIs do not test a difference between two models scored on one split; this does. Returns delta, its standard error, z and p. |
| `cdr.py` | `validate_cdrh3`, `validate_cdrh3_frame`, `hamming`, `full_cdr_mutation_count`, `hcdr3_mutation_count`, `collapse_to_hcdr3`, `assert_row_aligned` | CDR-H3 validation and the two mutation-count bases. Also the guards this project needed after being bitten: positional joins that silently fan out, and replicate collapses that are only valid when every compared scorer reads CDR-H3 alone. |
| `lowN_protocol.py` | `stratified_split`, `fixed_eval_split`, `run_learning_curve`, `run_learning_curve_fixed` | Low-label-budget protocol: stratified and fixed-test splits, learning-curve runners, summaries with intervals. |
| `stratify.py` | `classify_imgt_position`, `get_mutation_regions` | IMGT CDR-vs-framework position assignment. Exported but **off the current study path** — Mason and Absci vary only within CDRs, so stratification there is trivial; kept for extending to framework-mutation datasets. |
| `paths.py` | `result_path` | Repository plumbing, deliberately **not** re-exported from the package: resolves a result filename to `results/<dataset>/<name>.csv`. |

## 2. Running it — entry points

| File | What it does | Writes |
|---|---|---|
| `scripts/make_report.py` ▶ | Regenerates the complete results report from the committed CSVs. No raw data, weights, GPU or scorer dependencies. | `REPORT.md` (gitignored) |
| `scripts/merge_fitness.py` ▶ | Restores the source authors' measured values into the committed scored CSVs, for anyone who has downloaded the raw datasets themselves. | updates `results/*_all_scored.csv` |
| `scripts/strip_kydab_sequences.py` ▶ | Replaces KyDab sequences with a SHA-256 join key before promotion; Kymab's terms permit publishing derived results, not the sequences. | rewrites public `results/kydab/*.csv` |
| `pyproject.toml` | Packages `evaluation/` only. The study code is not part of the distribution. | — |

## 3. Keeping it honest — the guards 🔒

Seven checks. **Four ship in `tools/` and run in CI on every push**; three remain
private because they compare the published tree against an unpublished record
and cannot be reproduced from a clone.

It was seven until 2026-12-15, when `check_se_ranges.py` and
`check_kydab_parity.py` were absorbed into the number registry. Each pinned one
prose sentence to its artifact, which is what `docs/numbers.json` does
generically; folding them cost nothing and the registry gained multi-artifact
reads, membership filters, min/max/ratio aggregation and `cited_context`. All are standard-library only, so
CI needs nothing but an interpreter.

The three that ship are the ones whose result a reader can reproduce. That is the
whole selection criterion: a check nobody can run is a claim, not a check.

| Guard | Enforces | Portable |
|---|---|---|
| `tools/check_numbers.py` | Every registered number re-derives from its artifact and still appears wherever it is cited. Reads `numbers.json`, which stores selectors rather than values. | **ships + CI** |
| `tools/check_data_provenance.py` | Every dataset declares whether its sequences and measurements may be republished; an undeclared `results/` directory fails the commit. Classifies a tree as published by the absence of `lab_notebook/`, not by directory name — the old `.github`-suffix test called every clone private and skipped the rules while printing OK. | **ships + CI** |
| `check_public_safety.py` | No source measurements, no KyDab sequences, no absolute paths, no identity leaks in the public tree. | no |
| `check_markdown_claims.py` | Numeric consistency across markdown, public/private claim parity, layout counts, and no dangling path references. | no |
| `tools/check_script_imports.py` | Runnable scripts set `sys.path` before first-party imports, and every first-party import names a module the tree actually contains. | **ships + CI** |

---

# Part II — the study that used the harness

Not every file sits on the default reproduction path: some are robustness checks
(each answering one skeptical question — see `validation_checklist.md`), some
regenerate inputs from scratch, and a few are superseded but kept as the record.

## 4. Pipeline at a glance

```
download_*.py ─▶ (raw)         run_benchmark.py ⟲ ─▶ results/*_all_scored.csv  (model scores; committed)
                                                          │
scripts/merge_fitness.py ▶ restores measured values into the committed scored CSVs
                                                          │
              e1*/e2*/e4* ─────────────────────────────▶ results/*.csv (metrics)
              structures/score_antifold_* ⟲ ───────────▶ results/absci_antifold_*.csv
              figures/make_figures.py ─────────────────▶ figures/F1-F4.png
```

---

## 5. Design decisions (`DEC-NNN`)

Code comments cite short decision IDs. The decisions live in the project's dated
design log, which is not published; each entry records a choice, the alternatives
considered and why one was taken. The ones referenced from published code are:

| ID | Decision |
|---|---|
| DEC-003 | Fine-tune on raw CDR-H3 sequences rather than the variant embedded in the full VH, so the supervised arm sees exactly what the zero-shot arm scored. |
| DEC-004 | A logistic regression on 200 one-hot features dissolves the apparent LoRA signal — the finding that reframed the fine-tuning arm from "PLM works" to "PLM ties a trivial encoder". |
| DEC-007 | Use tie-corrected (midrank) Mann–Whitney for **every** rank statistic, after a strict-tier enrichment p-value turned out to rest on a score tie (0.028 → 0.075). |
| DEC-008 | Non-binders enter the few-shot regression at a censored floor (one log unit below the weakest measured binder) rather than being dropped, which would bias the target distribution upward. |
| DEC-009 | Low-N learning curves use one **fixed** held-out evaluation split across all budgets and seeds, so curves differ only in training size. |
| DEC-010 | Structure arm scope: fixed-backbone inverse folding on the 1N8Z crystal, scored on the full CDR basis. |
| DEC-011 | Structure and fine-tuning tools get isolated conda envs. Mixing conda and pip numeric stacks ships two OpenMP runtimes and aborts the process; the documented workaround warns of silently incorrect results, so it is refused rather than used. |
| DEC-012 | Release hygiene for this repository: computed columns only in `results/`, every published number backed by a committed artifact, no absolute paths, no third-party measured values. |

## 6. Zero-shot enrichment — Q1 (`experiments/e1*`)

| Script | Role | Output |
|---|---|---|
| `data/download_mason.py` ⟲ | Fetch + process the Mason 2021 FACS library into the CDR-H3 table (sequence, mutation count, label). Source data is not redistributed — see `data/raw/README.md`. | `data/processed/mason_cdrh3_enrichment.csv` |
| `data/download_absci.py` ⟲ | Same for the Absci HER2 SPR set (CDR sequences, Kd, binder flag). | `data/processed/absci_her2_spr.csv` |
| `data/download_kydab.py` ⟲ | Same for the KyDab multi-target panel used by the generalisation check. | `data/processed/kydab_paired_with_affinity.csv` |
| `run_benchmark.py` ⟲ | Score every model (BLOSUM/ESM-2/AbLang/AntiBERTy) over a dataset. Produces the scored tables everything else reads. Needs torch + weights; **not needed** if you use the committed scores. | `results/absci_all_scored.csv`, `results/mason_all_scored.csv` |
| `experiments/e1_antirank.py` ▶ | Improver enrichment / anti-ranking, strict + near tiers (the headline). Mann–Whitney with midrank ties, P@K, Recall@K, fold-improvement. | `absci_improver_metrics.csv`, `absci_near_improver_metrics.csv` |
| `experiments/e1b_mason_replication.py` ✓ | Second-assay check on Mason (binder retrieval) — the task-dependence result. Shows PLM enrichment **flips** when retrieving binders vs improvers. | `mason_binder_retrieval.csv` |
| `experiments/e1c_label_definition.py` ✓ | Is PLM enrichment just a low-mutation-count proxy? Correlates PLM AUROC with MutCount AUROC across 4 positive-set conditions. | `absci_mason_mechanism.csv` |
| `experiments/e1d_provenance_check.py` ✓ | Re-run E1 on the exactly-scored (HCDR3-only) subset — the ESM-2 partial-ρ demotion. Confirms CDR-H3–only results hold when HCDR1/2 variants are excluded. | `absci_e1d_provenance.csv` |
| `experiments/e1_tie_sensitivity.py` ✓ | Tie-consistent (midrank) vs stable-sort enrichment p-values. Diagnostic that moved strict-tier p from 0.028 → 0.075. | `absci_e1_tie_sensitivity.csv` |
| `experiments/e1_antirank_figure.py` ⊘ | Early E1 anti-ranking figure; superseded by F2 in `make_figures.py`. Kept as the analysis record. | `figures/figE1_improver_antirank.png` |

## 7. Low-N supervision & leakage — Q3 (`experiments/e2*`)

| Script | Role | Output |
|---|---|---|
| `experiments/e2_learning_curve.py` ▶ | Few-shot learning curve (Ridge on one-hot/compact vs MutCount) with sliding-window splits. | `absci_e2_lowN.csv`, `absci_e2_lowN_summary.csv` |
| `experiments/e2b_fixed_test.py` ✓ | Fixed held-out test protocol (all 5 strict improvers always in eval). Clean generalization test. | `absci_e2b_fixed.csv`, `absci_e2b_fixed_summary.csv` |
| `experiments/e2c_gp_and_ranker.py` ✓ | Additional scorer family (GP, parent-anchored Ridge, C1-Rank pairwise ranker). | `absci_e2c_groupc.csv`, `absci_e2c_groupc_summary.csv` |
| `experiments/e2d_embeddings.py` ✓ | Embedding-based supervised scorers (ESM-2 / AbLang features). Requires cached `.npy` from `extract_embeddings.py`. | `absci_e2d_emb.csv`, `absci_e2d_emb_summary.csv` |
| `experiments/e2e_leakage_diagnostic.py` ✓ | Quantify eval→train near-duplicate leakage in CDR-H3 Hamming distance (Fig F1). | `absci_e2e_leakage.csv` |
| `experiments/e2f_distance_split.py` ▶ | Leave-cluster-out distance-aware split — the keystone validity check. Guarantees no near-duplicate leakage. | `absci_e2f_distance_d{1,2}.csv`, `absci_e2f_distance_d{1,2}_summary.csv` |
| `experiments/e2g_distance_stratified.py` ✓ | Metric vs min-distance-to-train, seed-averaged — the correlation-vs-discovery reconciliation (Fig F4). Reports both Spearman ρ and near-AUROC per distance bin. | `absci_e2g_dist_stratified.csv` |
| `experiments/e2h_cutoff_sensitivity.py` ✓ | Near-tier cutoff (5/10/20%) + censoring-floor sensitivity. | `absci_sensitivity.csv` |
| `experiments/e2i_fullcdr_recheck.py` ✓ | Full-CDR (vs CDR-H3-only) re-run of leakage/curve — the foundational correction that moved leakage from 39.1%→26.3%. | `absci_fullcdr_recheck.csv` |

## 8. Structure arm — Q2 (`structures/`, `experiments/e4*`)

| Script | Role | Output |
|---|---|---|
| `structures/fetch_and_inspect_1n8z.py` ⟲ | Fetch + inspect the trastuzumab–HER2 crystal (PDB 1N8Z). Reports chain assignments and CDR-H3 loop residues. | `structures/pdb/` (gitignored) |
| `structures/score_antifold_crystal.py` ⟲ | AntiFold fixed-backbone scoring, HCDR3 window only (antifold env). | `absci_antifold_crystal.csv` |
| `structures/score_antifold_fullcdr.py` ⟲ | AntiFold over all heavy CDRs — HCDR1+2+3 (antifold env). | `absci_antifold_fullcdr.csv` |
| `experiments/e4_eval_crystal.py` ✓ | Enrichment metrics for the crystal scores. | `absci_e4_crystal_metrics.csv` |
| `experiments/e4_partial_correlation.py` ⊘ | Partial-ρ controlling mutation count, CDR-H3 basis. Superseded by e4b (full-CDR). | `absci_e4_partial_corr.csv` |
| `experiments/e4b_fullcdr_eval.py` ▶ | Full-CDR partial-ρ + tier-3 CI + leakage-inflation factor (the reported values). | `absci_e4b_fullcdr.csv` |

## 9. Generalization (KyDab) & re-evaluation

| Script | Role | Output |
|---|---|---|
| `experiments/kydab_eval.py` ▶ | KyDab per-antigen / pooled / null eval — out-of-distribution generalization check with bootstrap CI, BH-FDR, and Fisher-z pooling. `--out-suffix _strictpH72` writes the strict-pH sensitivity variants. | `kydab_eval_{pooled,per_antigen,null}[_strictpH72].csv`, `kydab_scores.csv` |
| `experiments/kydab_zeroshot_audit.py` ▶ | Audits that FDR table: are the two length baselines one variable (VH length = CDR-H3 length + a constant), and does any PLM signal survive partial Spearman controlling for CDR-H3 length. | `kydab_zeroshot_audit.csv` |
| `experiments/kydab_pool_parity.py` ▶ | Do the fine-tune and its evaluation describe the same antibodies? Attributes every train-only CDR-H3 to the `load_kydab` filter that removed it, and measures label disagreement between the two loaders. | `kydab_pool_parity.csv` |
| `lab_notebook/tools/check_kydab_parity.py` 🔒 | Pre-commit guard: pins the README's KyDab pool-parity paragraph to `kydab_pool_parity.csv`. Prose-to-artifact only; loader drift still needs a deliberate rerun. | — |
| `lab_notebook/tools/check_data_provenance.py` 🔒 | Pre-commit guard: every `results/<dataset>/` must have an entry in `data/provenance.json` declaring whether its sequences and measurements may be republished, and must comply. | — |
| `lab_notebook/tools/check_numbers.py` 🔒 | Pre-commit guard: re-derives every number in `docs/numbers.json` from its artifact and verifies it still appears in each file that cites it. Stores pointers, never values. | — |
| `reevaluate.py` ✓ | Recompute the v2 metric suite on the committed scored CSVs (no model re-run). | `absci_v2_metrics.csv`, `mason_v2_metrics.csv`, `absci_improver_ranks.csv` |
| `experiments/extract_embeddings.py` ⟲ | Cache mean-pooled PLM embeddings (ESM-2 1280-d, AbLang 768-d) consumed by `e2d_embeddings.py`. Requires GPU. | `*.npy` (gitignored) |

## 10. Fine-tuning — extends Q3 (`training/`)

| Script | Role | Output |
|---|---|---|
| `training/train_lora.py` ⟲ | LoRA fine-tune of ESM-2-650M on Mason / Absci (custom loop, not `Trainer`). Needs torch + GPU. | `training/checkpoints/<run>/` (config + log committed; weights gitignored) |
| `training/leak_check.py` ▶ | The diagnostic that earns the result: split-overlap check, nearest-train Hamming distribution, and one-hot / mutation-count baselines against the LoRA run. Pure pandas+sklearn — **no torch needed**. | `results/mason_finetune_baselines.csv` |
| `training/dataloader.py` 📦 | Dataset specs, dedup-by-sequence, stratified split. torch imported lazily so the leak check runs in the analysis env (DEC-011). | — |

*Every row of `mason_finetune_baselines.csv` carries its split diagnostics
(`split_type`, `median_nearest_train_hamming`, `frac_test_d_le_1`) so the metric
cannot be read apart from the caveat that qualifies it — this is a random
stratified split, an upper bound, not a distance-aware result.*

These produce committed artifacts and were previously misfiled under *Libraries*:

| File | What it does | Writes |
|---|---|---|
| `training/finetune_cv.py` ⟲ | K-fold cross-fitted LoRA: every variant scored by a model that never saw it. Needed because one held-out Absci split holds 2 strict and 7 near improvers. `--antigen` restricts KyDab to one project. | `<ds>_finetune_oof.csv` |
| `experiments/e5_finetune_improver.py` ▶ | Improver retrieval on the cross-fitted scores, against a one-hot logistic regression fitted on the SAME folds. Pool collapsed to one row per CDR-H3 first — every scorer here reads CDR-H3 only, so a recurring CDR-H3 is one input. | `absci_finetune_improver.csv` |
| `experiments/e5b_collapse_sensitivity.py` ▶ | Sensitivity check for that collapse: applies it to the finding-0 metrics and reports the shift. | `absci_e5b_collapse_sensitivity.csv` |
| `experiments/e6_kydab_finetune.py` ▶ | KyDab per-antigen affinity ranking: cross-fitted LoRA vs a 3-mer ridge on the same folds, paired-bootstrap difference. | `kydab_finetune_eval.csv` |

## 11. Shared study code 📦

| Module | Used by | Purpose |
|---|---|---|
| `experiments/absci_fewshot_common.py` | e1/e2/e4 (11×) | Shared Absci loader, feature builders (one-hot/compact/delta), censored targets, scorer factories (Ridge, GP, C1-Rank, embedding). |
| `evaluation/improver_metrics.py` | 13× | Improver / near-improver masks, tie-corrected enrichment (midrank MW), P@K / Recall@K, fold-improvement. |
| `evaluation/lowN_protocol.py` | 9× | Stratified splits, fixed-test splits, learning-curve runners, summaries with CIs. |
| `evaluation/metrics.py` | 16× | v2 metric suite (Spearman, Kendall, AUROC, AUPRC, P@K, best F1). |
| `evaluation/paths.py` | 29× | Resolves a result filename to its grouped location (`results/<dataset>/<name>.csv`), falling back to the legacy flat path if the grouped one is absent. Single source of truth for the results layout, so regrouping does not touch 29 call sites. |
| `evaluation/metrics.py` → `partial_spearman` | 3× | Spearman of x and y controlling for z, as Pearson on rank-residuals — the statistic behind every "does the signal survive controlling for mutation count?" claim. Was three copies in three scripts until 2026-10-27. |
| `evaluation/delong.py` | 2× | Paired DeLong test for two **correlated** ROC AUCs (fast midrank algorithm). Per-model bootstrap CIs do not test a difference between two models scored on the same split; this does. Returns delta, its standard error, z and p. |
| `evaluation/stratify.py` ⊘ | — (none) | IMGT/ANARCI CDR-vs-framework position assignment. **Not on the current path** — the Mason/Absci datasets vary only within CDRs, so stratification is trivial; retained for extending the benchmark to framework-mutation datasets. |
| `models/blosum.py` | `run_benchmark.py` | BLOSUM62 parental-anchored substitution scorer (sum of BLOSUM62 scores at mutated positions vs WT). |
| `models/esm2.py` | `run_benchmark.py` | ESM-2 (650M) masked-marginal scorer — masks each mutated position in full-VH context, sums log-odds vs WT. |
| `models/ablang_scorer.py` | `run_benchmark.py` | AbLang heavy-chain masked-marginal scorer, same mask-and-sum approach. |
| `models/antiberty_scorer.py` | `run_benchmark.py` | AntiBERTy (OAS-trained) masked-marginal scorer, same mask-and-sum approach. |
| `models/__init__.py` | — | Package marker (empty). |

## 12. Paired-comparison artifacts

These back the fine-tuning arm's central claim — that a LoRA-tuned ESM-2 and a
one-hot logistic regression cannot be told apart — and are read by the repository's
standard-error guard, which lives in the unpublished `lab_notebook/tools/`. A
reader of the public tree would otherwise find four CSVs with nothing pointing at
them.

| File | Contains |
|---|---|
| `absci_finetune_delong.csv`, `absci_finetune_delong_distance.csv` | Paired DeLong comparisons on Absci, random and distance-aware splits: delta, its standard error, z and p for each model pair. The `se_delta` column is the quoted 0.011–0.027 range. |
| `mason_finetune_delong.csv`, `mason_finetune_delong_distance.csv` | The same on Mason, where the larger n gives the 0.004–0.008 range. |
| `kydab_eval_pooled_strictpH72.csv`, `kydab_eval_per_antigen_strictpH72.csv`, `kydab_eval_null_strictpH72.csv` | The strict-pH sensitivity variants written by `kydab_eval.py --out-suffix _strictpH72`; identical analysis restricted to pH 7.2 measurements. |

## 13. Superseded artifacts, kept as the record ⊘

Seven committed CSVs are referenced by no script, doc or guard. They are kept
rather than deleted — this repository's convention is that a superseded result
stays as the record — but a reader should know they are not load-bearing.

| File | Superseded by | Why it stayed |
|---|---|---|
| `absci_e2f_distance_d1.csv`, `absci_e2f_distance_d1_summary.csv`, `absci_e2f_distance_d2.csv`, `absci_e2f_distance_d2_summary.csv` | `absci_e2g_dist_stratified[_fullcdr].csv` | e2f split at a single linkage distance; e2g bins the whole range and reports per-bin intervals, which is what the distance claim now rests on. |
| `absci_finetune_baselines.csv`, `absci_finetune_baselines_distance.csv`, `mason_finetune_baselines_distance.csv` | `*_finetune_delong[_distance].csv` | The baseline tables predate the paired DeLong comparison. Unpaired per-model numbers cannot test a difference between two models scored on the same split, which is the whole point of the fine-tuning arm. |

Everything else under `results/` is produced by a script in this map and read by
at least one script, document or guard.

## 14. Data & figures

| Script | Role |
|---|---|
| `data/download_{absci,mason,kydab}.py` ⟲ | Process each source dataset into the local (gitignored) tables. |
| `scripts/merge_fitness.py` ▶ | Restore stripped measured values (Kd / labels) into the committed scored CSVs. |
| `scripts/strip_kydab_sequences.py` ▶ | Replace KyDab `heavy_seq` / `heavy_cdr3` with a SHA-256 join key before promotion. Kymab's terms permit publishing derived results, not the sequences. | rewrites public `results/kydab/*.csv` |
| `figures/make_figures.py` ▶ | Render F1–F4 from the committed CSVs into `figures/`. |
| `figures/make_figure5_label_definition.py` ▶ | Render F5 (README hero) from `absci_mason_mechanism.csv` — the controlled label-definition sweep with bootstrap CIs and the paired DeLong p. |

## 15. Committed figures

| File | What it shows | Script |
|---|---|---|
| `F1_leakage.png` | Sequence-overlap leakage on the full-CDR basis (CDR-H3-only distance overstates: 39.1%→26.3% within Hamming ≤2, 14→0 exact duplicates). | `make_figures.py` |
| `F2_zeroshot_two_prior.png` | Two priors: parent-distance baselines enrich improvers; PLMs do not. Signed MW enrichment + near-AUROC. | `make_figures.py` |
| `F3_structure_counting.png` | Fixed-backbone IF reduces to counting: raw ρ → partial ρ controlling for mutation count (AntiFold +0.135 → ≈0). | `make_figures.py` |
| `F4_correlation_vs_discovery.png` | The advantage that generalizes (global ρ) is not the one that discovers (near-AUROC ≈ counting). | `make_figures.py` |

## 16. Configuration & documentation

| File | Purpose |
|---|---|
| `environment.yml` | Conda env for the main analysis stack (Python 3.10, scipy, torch, ablang, antiberty, fair-esm). |
| `environment_antifold.yml` | Isolated conda env for the E4 structure arm (AntiFold/ESM-IF, numpy 1.26 + torch 2.3). Separate because pinned deps conflict with the analysis stack. |
| `.gitignore` | Excludes `data/raw/`, model weights, `.npy` embeddings, `__pycache__/`, OS files. |
| `LICENSE` | MIT (code and computed outputs). |
| `README.md` | Repo-level README with motivation, research questions, findings, evaluation protocol, quickstart. |
| `docs/CODEMAP.md` | This file. |
| `docs/validation_checklist.md` | Full robustness / self-audit log (A1–E3). Names every skeptical check, the question it fixed, the outcome, and the committed artifact. |
| `data/raw/README.md` | Access instructions for the three source datasets (Mason, Absci, KyDab) and what ships in `results/`. |
| `figures/README.md` | Figure-level captions mapping each PNG to the result it visualises. |
