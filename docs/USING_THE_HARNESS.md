# Using the harness on your own model

This is the document to read if you have an antibody variant-fitness model and
want to know whether your reported number means what you think it means.

The harness scores *rankings*, not sequences. It takes the scores your model
already produced and the measurements you already have, and it reports them in a
way that makes the evaluation choices visible. It contains no models and will not
run yours.

---

## Install

```bash
git clone https://github.com/huldachen/antibody-plm-benchmark
cd antibody-plm-benchmark
pip install -e .
```

Requires Python ≥ 3.10 and numpy / pandas / scipy / scikit-learn. Model
dependencies (torch, transformers, ESM, AbLang, AntiBERTy) are an optional
`[scorers]` extra and are **not needed** — they exist only to reproduce this
repository's own study.

## What you need

Three things, as plain arrays over the same variants in the same order:

| | | |
|---|---|---|
| `scores` | your model's output | higher = predicted fitter |
| `fitness` | the measurement | higher = fitter (e.g. −log Kd, enrichment) |
| `parent_fitness` | the parent's measurement | a single float |

If your fitness is Kd or IC50, negate or log-negate it first — everything here
assumes higher is better. If you have no parent, the beat-parent tier does not
apply and you want `near_improver_mask` alone.

**Two things that will bite you.** Take `parent_fitness` from the data rather
than typing a rounded literal, or the parent will appear in its own improver
tier. And if your table contains the parent row, decide whether it belongs in the
pool being ranked — it is not a candidate, and leaving it in inflates the
denominator by one and the positive count by zero.

## The five-minute version

```python
import numpy as np
from evaluation import (improver_mask, near_improver_mask,
                        beat_parent_enrichment, delong_test, partial_spearman)

# Read the parent's fitness from the data. Do not type it in: rounding it to
# 8.712 when the measurement is 8.712198 makes the parent beat itself, and your
# improver tier silently gains a member that is the parent. This example was
# written with the constant and produced 6 improvers where the answer is 5.
parent = float(df.loc[df["NumMutations"] == 0, "neg_log_Kd"].iloc[0])

strict = improver_mask(fitness, parent)          # beats the parent
near   = near_improver_mask(fitness, 0.10)       # top decile, a robust tier

print(strict.sum(), "improvers of", len(fitness))

# Budget-matched retrieval: what a plate's worth of picks would return.
print(beat_parent_enrichment(scores, fitness, parent, ks=(10, 30, 96)))

# Is your model better than a baseline, or just differently noisy?
print(delong_test(near.astype(int), scores, baseline_scores))

# Does the signal survive the obvious confound?
print(partial_spearman(scores, fitness, mutation_counts))
```

## The four choices the harness makes you state

Each of these changes which model looks best. The harness does not pick for you;
it makes the pick explicit.

### 1. What counts as a positive

`improver_mask(fitness, parent)` is beat-parent. `near_improver_mask(fitness,
top_frac)` is the top fraction, which is more robust when improvers are rare.
**Report both.** On this repository's own data the two definitions reverse the
ranking of a mutation counter against an antibody language model, with every
other input held fixed — see the key results in the README.

To define a tier your own way, pass a boolean array as `positive_mask` to
`beat_parent_enrichment` or `improver_retrieval_at_k`; the retrieval machinery,
tie handling and bootstrap do not care how the mask was made.

### 2. The budget

`ks=(10, 30, 96)` should be the number of variants you can actually synthesize
and assay. A precision@100 is not decision-relevant if your plate holds 96. Ties
at the K boundary are resolved by averaging over `n_tiebreaks` random draws
within the tied group, seeded by `random_state`, because a scorer with coarse
output otherwise gets credit for ordering it did not produce.

### 3. The control variable

```python
rho, p = partial_spearman(scores, fitness, mutation_counts)
```

Pass whatever your score might be reading instead of the thing you care about.
For combinatorial libraries that is usually the number of mutations from the
parent. **Report the control you used beside the number**: a partial correlation
quoted without its control variable cannot be reconciled with its own raw
correlation, and a reader who tries will conclude the arithmetic is broken.

Note that the count itself is a choice — over CDR-H3 alone, or over all CDRs.
`evaluation.cdr` provides both (`hcdr3_mutation_count`, `full_cdr_mutation_count`)
and they disagreed on 247 of 1,266 variants here.

### 4. The split

`stratified_split(n, n_train, strata, seed)` gives a label-stratified random
split. For combinatorial libraries a random split is optimistic: held-out
variants sit a few substitutions from training ones. Bin your test set by Hamming
distance to the nearest training variant and report performance per bin — on this
data a supervised model kept a correlation that survived while its advantage over
a parameter-free counter shrank threefold.

## Comparing two scorers properly

Two AUROCs computed on the same rows are correlated, so an unpaired test
overstates significance.

```python
d = delong_test(labels.astype(int), score_a, score_b)
print(d["auc_a"], d["auc_b"], d["delta"], d["se_delta"], d["p"])
```

Report `se_delta`. A delta of +0.0015 against a standard error of 0.017 is a tie
with a number attached; the same delta reported alone invites the reader to
believe something happened.

## Sanity checks worth stealing

`evaluation.cdr` holds the checks this project needed after being bitten:

- `validate_cdrh3(seq, parent=None)` — returns a reason string, or `""` if the
  CDR-H3 is usable. Catches stop codons, implausible lengths, and annotations
  that are not anchored after Cys104.
- `assert_row_aligned(left, right, key)` — positional joins that silently fan out
  are the most expensive mistake made in this repository.
- `collapse_to_hcdr3(df)` — collapse replicates **only** when every compared
  scorer is a function of the CDR-H3 alone. If some read the full chain, the
  collapse is wrong; see `experiments/kydab_zeroshot_audit.py` for a case where
  it was.

## Adopting the guards

Three checks ship in `tools/` and run in CI on every push; you can run them on a
clone with no environment at all. Two more stay in the maintainer's private tree
because they compare this repository against an unpublished record. The two worth
lifting into your own project are both standard-library only:

| guard | what it enforces |
|---|---|
| `check_numbers.py` | every quoted number re-derives from its artifact, and still appears wherever it is cited. Reads `docs/numbers.json`, which stores selectors into CSVs rather than values, so the CSVs stay the only source of truth |
| `check_data_provenance.py` | every dataset declares whether its sequences and its measurements may be republished, and a results directory with no declaration fails the commit |

Both are standard-library only, so a pre-commit hook can run them without your
project environment.

## Where to look for what

| you want | read |
|---|---|
| what every script does and what it writes | `docs/CODEMAP.md` |
| what a term means here | `docs/GLOSSARY.md` |
| which number came from which artifact | `docs/numbers.json` |
| what has been corrected, and why | `docs/corrections.md` |
| every table, interval and sensitivity check | run `python scripts/make_report.py` |
| what may be republished per dataset | `data/provenance.json` |
| how to restore the measured values | `data/raw/README.md` |

## What the harness will not do

- It will not score sequences. Bring your own scores.
- It will not tell you a model is good. It reports what you measured and makes
  the choice of measurement visible.
- It will not fix a small test set. The improver tiers here are 5 and 42
  variants; the functions return intervals, and you should print them.

## Quoting these numbers somewhere else

A CV, a slide, a profile page or a talk should not hold its own copy of a number
from this study. `docs/numbers.lock.json` is the contract: a resolved snapshot of
every registered value, regenerated and re-verified on each push, so anything
downstream can read it instead of remembering.

```bash
# from a clone
python tools/check_numbers.py . --get e5.lora_vs_onehot.delta --lock
# +0.0015

# or with nothing but the snapshot
curl -sO https://raw.githubusercontent.com/huldachen/antibody-plm-benchmark/main/docs/numbers.lock.json
python -c "import json;print(json.load(open('numbers.lock.json'))['numbers']['e5.lora_vs_onehot.delta']['value'])"
```

Each entry carries `value`, `basis`, `row_set` and `artifact`, so a generator can
print the number *and* the control basis it was computed on -- which is the part
that gets dropped when a figure is copied by hand. Keys are stable; a value that
moves is updated in place and its old reading is kept in the registry's
`superseded` history, so a consumer reading by key always gets the current one.
