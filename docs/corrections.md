# Corrections

Moved out of the README on 2026-12-14 (DEC-013): the landing page shows the key
results, and `scripts/make_report.py` inlines this file into the generated
report. Nothing here is abbreviated — a correction log that gets shortened for
presentation is worth very little.

## Log

Several early numbers moved under scrutiny. Corrected values are below; the full
log is in `docs/validation_checklist.md`.

- **Full-CDR basis.** The first analysis scored CDR-H3 only; Absci variants also
  vary in HCDR1/HCDR2. Re-ran on the complete 29-position basis. Conclusions held.
- **Leakage overstated.** CDR-H3-only distance exaggerated near-duplication:
  within-Hamming-≤2 overlap 39.1% → 26.3%, exact duplicates 14 → 0 — measuring
  on CDR-H3 alone overstated leakage by about 1.5×. This is a **basis**
  correction, not the distance-aware split (that is the separate e2f arm).
- **A signal demoted.** ESM-2's partial correlation is nominally anti-fitness
  (ρ = −0.111, p = 0.023; −0.124, p = 0.011 controlling for full-CDR count). It
  does not survive restricting to the 398 binders ESM-2 scores correctly —
  CDR-H3-only variants — where it falls to **ρ = −0.057, p = 0.26**. Dropped on
  that provenance evidence; the signal is *stronger*, not weaker, on the
  full-CDR basis — which is why the earlier "full-CDR re-scoring" explanation was
  itself wrong.
- **Tie correction.** Strict-tier enrichment p rested on a score tie; midrank
  Mann–Whitney moved it 0.028 → 0.075. Now applied to every rank statistic.
- **Mason flipped the thesis.** I expected the anti-ranking to replicate; instead
  the antibody PLMs *enrich* binders there (ESM-2 does not). The sign depends on
  the task — this became load-bearing rather than a failed replication.
- **Testing differences, not intervals.** Per-model bootstrap CIs do not test a
  difference between two correlated AUCs; added a paired DeLong test
  (`evaluation/delong.py`).
