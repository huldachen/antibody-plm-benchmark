"""
Evaluation harness for antibody variant-fitness and improver-retrieval claims.

Three 2026 benchmarks reach different conclusions about the same model class
because they measure different quantities: whether a ranking is scored against
binders or against variants that beat the parent, whether held-out variants are
near-duplicates of training ones, and whether a score is credited for correlating
with the number of mutations it carries. Each choice changes which model looks
best, and each is usually implicit. This package makes them explicit.

It deliberately contains no models and no findings. Every phenomenon it checks
for has been reported elsewhere (see `paper/note/applications_note.md`); what is
provided here is the measurement, with the choice surfaced.

Quick start
-----------
>>> from evaluation import improver_mask, near_improver_mask, delong_test
>>> mask = improver_mask(neg_log_kd, parent=8.712)      # beat-parent tier
>>> near = near_improver_mask(neg_log_kd, top_frac=0.10)  # robust relaxed tier

Three habits this package is built around, stated because they are the unusual
part and callers will otherwise be surprised by them:

1. **A reduction that cannot say what it measured raises.** `collapse_to_hcdr3`
   refuses to average a column it was not told is safe to average, and
   `assert_row_aligned` exists because a positional join that silently fans out
   is the failure this project has hit most often.
2. **A partial correlation carries its control.** `partial_spearman` returns the
   statistic; the caller is expected to report the control variable beside it,
   because a partial rho quoted without its control cannot be reconciled with its
   own raw rho.
3. **Tiers are separated, never merged.** Binder retrieval and improver retrieval
   are different tasks and the package will not compute one and label it the
   other.

`evaluation.paths` is repository plumbing for locating `results/` and is
deliberately not re-exported.
"""

from evaluation.cdr import (
    assert_row_aligned,
    collapse_to_hcdr3,
    full_cdr_mutation_count,
    hamming,
    hcdr3_mutation_count,
    validate_cdrh3,
    validate_cdrh3_frame,
)
from evaluation.delong import delong_test
from evaluation.improver_metrics import (
    beat_parent_enrichment,
    evaluate_improver_retrieval,
    improver_mask,
    improver_retrieval_at_k,
    near_improver_mask,
    random_baseline_metrics,
)
from evaluation.lowN_protocol import (
    fixed_eval_split,
    run_learning_curve,
    run_learning_curve_fixed,
    stratified_split,
)
from evaluation.metrics import (
    auc_roc,
    auprc,
    best_f1,
    kendall_tau,
    partial_spearman,
    precision_at_k,
    precision_at_k_beat_reference,
    spearman_correlation,
)
from evaluation.stratify import classify_imgt_position, get_mutation_regions

__version__ = "0.1.0.dev0"

__all__ = [
    # tiers — the distinction the package exists to enforce
    "improver_mask",
    "near_improver_mask",
    "improver_retrieval_at_k",
    "beat_parent_enrichment",
    "evaluate_improver_retrieval",
    "random_baseline_metrics",
    # metrics
    "spearman_correlation",
    "partial_spearman",
    "auc_roc",
    "auprc",
    "best_f1",
    "kendall_tau",
    "precision_at_k",
    "precision_at_k_beat_reference",
    # paired comparison of correlated AUROCs
    "delong_test",
    # splits and low-label-budget protocol
    "stratified_split",
    "fixed_eval_split",
    "run_learning_curve",
    "run_learning_curve_fixed",
    # CDR handling
    "validate_cdrh3",
    "validate_cdrh3_frame",
    "hamming",
    "full_cdr_mutation_count",
    "hcdr3_mutation_count",
    "collapse_to_hcdr3",
    "assert_row_aligned",
    # stratification
    "classify_imgt_position",
    "get_mutation_regions",
    "__version__",
]
