#!/usr/bin/env python3
"""
Canonical CDR sequence utilities: the Absci WT CDRs, the two mutation-count
bases, and the row-alignment check that positional joins depend on.

Why this module exists
----------------------
Two distinct quantities were being recomputed ad hoc in several scripts, each
with its own copy of the WT dictionary and its own inline Hamming function:

  * **CDR-H3 count** — the ``NumMutations`` column in the scored CSVs. Despite
    the generic name it counts **HCDR3 only** (13 positions). It is produced by
    ``data/download_absci.py`` as ``count_mutations(hcdr3)``.
  * **full-CDR count** — Hamming over all three heavy CDRs (29 varying
    positions). Absci variants also vary in HCDR1 (6/8 positions) and HCDR2
    (6/8), so the two counts are **not** interchangeable: they differ on 247 of
    1266 Absci rows and correlate at only ρ = 0.749.

Quoting a partial correlation without saying which basis it controlled for is
unreconcilable, and the generic column name has already misled at least one
reader into comparing a CDR-H3-controlled number against a full-CDR one. Both
bases now come from here, named for what they are.

See also: lab_notebook/entries/2026-07-08.md (where the HCDR1/2 variation was
first caught) and docs/GLOSSARY.md ("control basis").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Parent (trastuzumab) heavy-chain CDRs, Absci boundary convention.
ABSCI_WT_CDRS = {
    "HCDR1": "GFNIKDTY",
    "HCDR2": "IYPTNGYT",
    "HCDR3": "SRWGGDGFYAMDY",
}

#: The three heavy CDRs, in the order used for one-hot feature construction.
CDR_COLUMNS = ("HCDR1", "HCDR2", "HCDR3")

#: Scored columns that are a function of HCDR3 alone, so collapsing the pool to
#: one row per HCDR3 loses nothing from them. Verified on
#: ``results/absci/absci_all_scored.csv``: across the 17 HCDR3 values that recur
#: (43 rows), every one of these columns is constant within the group, while
#: HCDR1 varies in 11 groups and HCDR2 in 15. The zero-shot scorers are
#: masked-marginal over CDR-H3 only, and ``NumMutations`` is the HCDR3 count.
HCDR3_ONLY_COLUMNS = ("NumMutations", "BLOSUM62_score", "ESM2_score", "AbLang_score")


#: The 20 residues every antibody PLM in this benchmark has in its vocabulary.
#: AbLang-1, AbLang-2 and AntiBERTy reject anything else outright; ESM-2 maps it
#: to <unk> and scores on regardless, which is worse -- a silent wrong answer.
CANONICAL_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")

#: Plausible CDR-H3 length bounds. KyDab's own distribution runs 6 to 22 at the
#: 99th percentile and then jumps straight to 53, 54 and 75, so 35 sits in empty
#: space -- wide enough to admit every real CDR-H3 here, narrow enough to catch a
#: string that is actually framework.
CDRH3_MIN_LEN = 5
CDRH3_MAX_LEN = 35


def validate_cdrh3(cdr3: str, parent: str | None = None) -> str:
    """Say why a CDR-H3 is unusable, or return "" if it is fine.

    Written after nine typhi-01 and one pertussis CDR-H3 reached
    `training/finetune_cv.py` and were trained on. Both loaders filtered on
    properties of the *parent heavy chain* -- non-canonical residues, length
    <= 158 -- and neither checked the CDR-H3 itself, which is the actual model
    input. A 75-residue string of framework was therefore tokenized at
    `max_length=32` and silently truncated, and a CDR-H3 carrying a stop codon
    was scored by ESM-2 as <unk>.

    Three independent things can be wrong, and they are not the same defect:

    * **Non-canonical residues.** A `*` is a stop codon, so the rearrangement is
      non-productive and the sequence is not a functional CDR-H3 at all. An `X`
      is an unresolved base. Neither is a residue a model can score.
    * **Implausible length.** Framework captured by a failed annotation shows up
      here, not in the residue alphabet.
    * **Lost anchors.** A real CDR-H3 begins immediately after the conserved
      Cys104 and is immediately followed by FR4. When the parent chain is
      available this is the only check that catches a boundary that slipped
      while the residues stayed legal.

    There is deliberately **no downstream anchor**. Both candidates were tried
    against KyDab's 837 evaluated antibodies and both reject real sequences:

    * requiring Trp118 immediately after the CDR-H3 fails 4, whose CDR-H3s are
      beyond reproach -- proper Cys104, canonical ``...GMDV``/``...HMDV`` ends --
      but whose FR4 reads ``GGQGTT``, the Trp mutated to Gly;
    * requiring FR4's ``GQG`` fails 79, because that motif is not conserved
      here at all: ``WGRGTL`` occurs 50 times, alongside ``WGHGTT``, ``WGLGTT``,
      ``WGPGTT``, ``WAQGTT`` and ``WTSGAK``.

    Neither catches anything the other three rules miss on this data -- the
    boundary failures are caught by the Cys104 check and the duplication cases
    by length -- so both were dropped rather than carried as a source of false
    rejections. The cost is stated plainly: a CDR-H3 that starts correctly after
    Cys104 but ends in the wrong place would pass this validator. Nothing here
    detects that, and nothing should pretend to.

    The anchors can also be intact around a string that is still wrong: KyDab's
    three over-length cases come from heavy chains carrying a tandem FR2-FR3
    duplication, where the annotator spanned from the first Cys to the last Trp
    and swallowed the duplicate. Hence the length check as well as the anchors.

    Parameters
    ----------
    cdr3 : str
        The annotated CDR-H3.
    parent : str, optional
        The parent heavy-chain sequence. When given, the Cys/Trp anchors are
        checked; when absent, they are not, and the reason says so by omission.

    Returns
    -------
    str
        Empty string if the CDR-H3 is usable, else a short reason naming the
        first failure, suitable for grouping drops by cause.

    Examples
    --------
    The example sequences are synthetic -- the canonical alphabet in order, not
    any dataset's antibody. KyDab's terms do not permit redistributing its
    sequences, and a docstring is redistribution like any other file.

    >>> validate_cdrh3("ACDEFGHIKLMNPQRSTVWY")
    ''
    >>> validate_cdrh3("ACDEF*HIKLMNPQRSTVWY")
    'non-canonical-residues:*'
    >>> validate_cdrh3("ACD")
    'length-3<5'
    """
    if not isinstance(cdr3, str) or not cdr3:
        return "empty"
    bad = sorted(set(cdr3.upper()) - CANONICAL_AA)
    if bad:
        return "non-canonical-residues:" + "".join(bad)
    if len(cdr3) < CDRH3_MIN_LEN:
        return f"length-{len(cdr3)}<{CDRH3_MIN_LEN}"
    if len(cdr3) > CDRH3_MAX_LEN:
        return f"length-{len(cdr3)}>{CDRH3_MAX_LEN}"
    if parent:
        i = parent.find(cdr3)
        if i < 0:
            return "not-a-substring-of-parent"
        pre = parent[i - 1] if i > 0 else ""
        if pre != "C":
            return f"preceding-residue-{pre or '^'}-not-C"
    return ""


def validate_cdrh3_frame(df: pd.DataFrame, cdr3_col: str = "heavy_cdr3",
                         parent_col: str | None = "heavy_seq",
                         label: str = "", drop: bool = False) -> pd.DataFrame:
    """Apply `validate_cdrh3` across a frame, REPORTING every rejection.

    Reporting is the point. Ten KyDab antibodies were dropped by side effects of
    unrelated heavy-chain filters and nothing recorded it, which is how the
    training and evaluation pools came to disagree unnoticed for months. A
    filter that cannot say what it removed is how that happens again.

    Parameters
    ----------
    df : pandas.DataFrame
        Frame to check.
    cdr3_col : str
        Column holding the CDR-H3.
    parent_col : str, optional
        Column holding the parent heavy chain, or None to skip anchor checks.
    label : str
        Prefix for the printed report, e.g. "kydab/typhi-01".
    drop : bool
        If True, return only the valid rows. If False (default), return the
        frame unchanged and report only -- use this where removing rows would
        move a published number.

    Returns
    -------
    pandas.DataFrame
        The frame, filtered when `drop` is set, otherwise unchanged.
    """
    parents = df[parent_col].astype(str) if parent_col and parent_col in df else None
    reasons = [
        validate_cdrh3(str(c), parents.iloc[i] if parents is not None else None)
        for i, c in enumerate(df[cdr3_col])
    ]
    bad = [r for r in reasons if r]
    if bad:
        counts: dict[str, int] = {}
        for r in bad:
            counts[r] = counts.get(r, 0) + 1
        verb = "dropping" if drop else "KEEPING (report only)"
        print(f"[cdrh3] {label or cdr3_col}: {len(bad)} of {len(df)} rows fail "
              f"validation -- {verb}:")
        for reason, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"[cdrh3]    {n:>4}  {reason}")
    if drop:
        keep = [i for i, r in enumerate(reasons) if not r]
        return df.iloc[keep]
    return df


def hamming(seq: str, wt: str) -> int:
    """Hamming distance between equal-length strings; 0 if lengths differ.

    Parameters
    ----------
    seq : str
        Variant sequence.
    wt : str
        Reference (parent) sequence.

    Returns
    -------
    int
        Number of differing positions, or 0 when the lengths disagree. The
        length guard mirrors the scored CSVs, which carry a ``SameLength``
        column precisely because a minority of variants are indels.
    """
    seq = str(seq)
    if len(seq) != len(wt):
        return 0
    return sum(a != b for a, b in zip(seq, wt))


def full_cdr_mutation_count(
    df: pd.DataFrame, wt: dict[str, str] | None = None
) -> np.ndarray:
    """Mutation count over all three heavy CDRs (the 29-position basis).

    Parameters
    ----------
    df : pandas.DataFrame
        Frame carrying HCDR1, HCDR2 and HCDR3 columns.
    wt : dict of str to str, optional
        Parent CDRs. Defaults to :data:`ABSCI_WT_CDRS`.

    Returns
    -------
    numpy.ndarray
        Float array of total CDR Hamming distance from the parent.

    Notes
    -----
    This is **not** the ``NumMutations`` column, which counts HCDR3 only. Use
    :func:`hcdr3_mutation_count` to recompute that one from sequence.
    """
    wt = ABSCI_WT_CDRS if wt is None else wt
    total = np.zeros(len(df), dtype=float)
    for col in CDR_COLUMNS:
        wt_seq = wt[col]
        total += np.array([hamming(s, wt_seq) for s in df[col]], dtype=float)
    return total


def hcdr3_mutation_count(
    df: pd.DataFrame, wt: dict[str, str] | None = None
) -> np.ndarray:
    """Mutation count over HCDR3 only — what ``NumMutations`` holds.

    Parameters
    ----------
    df : pandas.DataFrame
        Frame carrying an HCDR3 column.
    wt : dict of str to str, optional
        Parent CDRs. Defaults to :data:`ABSCI_WT_CDRS`.

    Returns
    -------
    numpy.ndarray
        Float array of HCDR3 Hamming distance from the parent.
    """
    wt = ABSCI_WT_CDRS if wt is None else wt
    return np.asarray(df["HCDR3"].apply(lambda s: hamming(s, wt["HCDR3"])), dtype=float)


def assert_row_aligned(left: pd.DataFrame, right: pd.DataFrame,
                       key: str = "HCDR3", what: str = "") -> None:
    """Verify two frames are row-for-row aligned before a positional join.

    Parameters
    ----------
    left, right : pandas.DataFrame
        Frames about to be combined by position (``right[col].values`` assigned
        into ``left``).
    key : str, optional
        Column that must agree elementwise. Default "HCDR3".
    what : str, optional
        Label for the error message.

    Raises
    ------
    SystemExit
        If the row counts differ or the key column does not match elementwise.

    Notes
    -----
    A positional join is the *correct* choice here, not a shortcut: HCDR3 is
    **not** a unique key in the Absci pool (17 values repeat across 43 rows,
    because variants sharing a CDR-H3 can differ in HCDR1/HCDR2 and carry
    different Kd). A ``merge(..., on="HCDR3")`` therefore fans rows out rather
    than aligning them. What the positional join needs is the guarantee that
    both files were written in the same order -- which this asserts instead of
    assuming.
    """
    tag = f" ({what})" if what else ""
    if len(left) != len(right):
        raise SystemExit(
            f"row-alignment check failed{tag}: {len(left)} vs {len(right)} rows"
        )
    if key in left.columns and key in right.columns:
        bad = int((left[key].values != right[key].values).sum())
        if bad:
            raise SystemExit(
                f"row-alignment check failed{tag}: {bad} rows disagree on {key}; "
                "the two files are not in the same order, so a positional join "
                "would silently mis-pair scores"
            )


def collapse_to_hcdr3(
    df: pd.DataFrame,
    constant: tuple[str, ...] = HCDR3_ONLY_COLUMNS,
    averaged: tuple[str, ...] = ("neg_log_Kd",),
    label: str | None = "Binder",
) -> pd.DataFrame:
    """Collapse the pool to one row per HCDR3, for HCDR3-only model comparisons.

    Parameters
    ----------
    df : pandas.DataFrame
        Scored variants, one row each, carrying an HCDR3 column.
    constant : tuple of str, optional
        Columns asserted to be constant within an HCDR3 group, and carried
        through unchanged. Defaults to :data:`HCDR3_ONLY_COLUMNS`.
    averaged : tuple of str, optional
        Columns averaged within a group, skipping missing values. Defaults to
        ``("neg_log_Kd",)``.
    label : str or None, optional
        Binary column asserted to be *concordant* within a group rather than
        aggregated. Pass None to skip.

    Returns
    -------
    pandas.DataFrame
        One row per HCDR3, in order of first appearance (so the result is
        deterministic given the input order).

    Raises
    ------
    SystemExit
        If a `constant` column varies within a group (the collapse would lose
        information), or if `label` is discordant within a group.

    Notes
    -----
    Use this only when **every** scorer being compared is a function of HCDR3
    alone -- then an HCDR3 that recurs is one input, and leaving its rows in
    counts one prediction several times over. On Absci that is 17 CDR-H3s
    across 43 rows, one of them appearing 7 times.

    It is the wrong transform for a full-variant analysis. Variants sharing a
    CDR-H3 are *different molecules*: within ``ARSGGSSYYYYDY`` two of seven
    bind and five do not, and the two binders of ``ARVGGRGYYYYDY`` differ by
    0.47 log units (about 3-fold in Kd) on a single HCDR1 substitution. That
    spread is real affinity information, and it is exactly what an HCDR3-only
    model cannot see -- so it is label noise *for such a model* and a signal
    for anything that reads HCDR1/HCDR2.

    `label` is asserted, not aggregated, on purpose. Choosing between "any
    member binds" and "all members bind" would be a scientific decision, and
    it is one this pool does not currently force: the only two discordant
    groups on Absci (``ARSGGSSYYYYDY``, ``ASSGGSSYYYYDY``) carry no out-of-fold
    score, so they never reach the comparison. If a future scoring run includes
    them, this raises instead of silently picking a side.
    """
    if "HCDR3" not in df.columns:
        raise SystemExit("collapse_to_hcdr3: frame has no HCDR3 column")
    groups = df.groupby("HCDR3", sort=False)

    for col in constant:
        if col not in df.columns:
            continue
        varying = groups[col].nunique(dropna=False)
        bad = varying[varying > 1]
        if len(bad):
            raise SystemExit(
                f"collapse_to_hcdr3: {col} is not constant within "
                f"{len(bad)} HCDR3 group(s) (e.g. {bad.index[0]}); collapsing "
                "would discard real variation, so this column is not HCDR3-only"
            )
    if label is not None and label in df.columns:
        varying = groups[label].nunique(dropna=False)
        bad = varying[varying > 1]
        if len(bad):
            raise SystemExit(
                f"collapse_to_hcdr3: {label} is discordant within "
                f"{len(bad)} HCDR3 group(s) ({list(bad.index)}); aggregating it "
                "would be a scientific choice, not a bookkeeping one -- decide "
                "it explicitly rather than here"
            )

    agg = {c: "first" for c in constant if c in df.columns}
    agg.update({c: "mean" for c in averaged if c in df.columns})
    if label is not None and label in df.columns:
        agg[label] = "first"
    # Every other column is DROPPED rather than reduced with "first". HCDR1 and
    # HCDR2 are the reason: they differ within 11 and 15 of the 17 groups, so
    # "first" would hand back a frame whose HCDR1/HCDR2 belong to one member
    # while its neg_log_Kd is the group mean -- a row describing no real
    # molecule. A caller that needs them should not be collapsing.
    return groups.agg(agg).reset_index()
