"""Selectivity, rejection reasons, construction profile, validation sample.

The v1 paper reported one number for this stage — how many premises survived —
which is not enough for a reader to judge a filter. These four tables are what
validation asks for, and they are cheap to produce once eligibility
returns reasons rather than booleans.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

import pandas as pd

from .assembly import LABEL_BY_VARIANT, VARIANT_COLUMNS
from .stats import sample_size_for_proportion

REJECT_SHEET_COLUMNS = [
    "annotation_id",
    "premise",
    "hypothesis",
    "annotator_admissible",
    "rejection_reason",
    "category",
    "reason_population_count",
]

PRESENT_PROGRESSIVE = r"\b(?:está|estão)\s+\S+ndo\b"
PERIPHRASTIC_PASSIVE = r"\b(?:está|estão)\s+sendo\b"
RELATIVE_CLAUSE = r"\bque\b"
INTERNAL_COMMA = r"\s,\s"
ADVERBIAL_SUBORDINATOR = (
    r"\b(?:enquanto|quando|porque|embora|apesar|antes de|depois de)\b"
)

SUBJECT_DETERMINER_CLASSES: dict[str, tuple[str, ...]] = {
    "indefinite singular": ("um", "uma"),
    "definite": ("o", "a", "os", "as"),
    "numeral": ("dois", "duas", "três", "quatro", "cinco", "seis"),
    "indefinite plural": ("uns", "umas", "alguns", "algumas", "vários", "várias"),
}


def selectivity_table(stage_counts: Sequence[tuple[str, int]]) -> pd.DataFrame:
    """Items entering and leaving each pipeline step."""
    rows = []
    for position, (stage, remaining) in enumerate(stage_counts):
        previous = stage_counts[position - 1][1] if position else remaining
        rows.append(
            {
                "stage": stage,
                "remaining": remaining,
                "dropped": previous - remaining,
                "retained_pct": remaining / stage_counts[0][1] if stage_counts else 0.0,
            }
        )
    return pd.DataFrame(rows)


def rejection_histogram(reasons: Iterable[str], top: int = 25) -> pd.DataFrame:
    """Why items were rejected, most frequent first.

    Reason codes carry a lemma after a colon (`premise_privative:sem`); the
    coarse category is reported alongside so both granularities are visible.
    """
    counter = Counter(reason for reason in reasons if reason != "accepted")
    total = sum(counter.values())
    rows = [
        {
            "reason": reason,
            "category": reason.split(":")[0],
            "count": count,
            "share": count / total if total else 0.0,
        }
        for reason, count in counter.most_common(top)
    ]
    return pd.DataFrame(rows)


def _classify_determiner(clause: str) -> str:
    words = clause.split()
    first = words[0].lower() if words else ""
    for class_name, forms in SUBJECT_DETERMINER_CLASSES.items():
        if first in forms:
            return class_name
    return "other"


def construction_profile(clauses: pd.Series) -> pd.DataFrame:
    """Surface shape of the surviving clauses.

    Reported so the paper can scope its claims honestly: if 70% of items share
    one template, the benchmark measures negation on that template.
    """
    total = len(clauses)
    patterns = {
        "present progressive (está V-ndo)": PRESENT_PROGRESSIVE,
        "periphrastic passive (está sendo)": PERIPHRASTIC_PASSIVE,
        "relative clause ('que')": RELATIVE_CLAUSE,
        "internal comma": INTERNAL_COMMA,
        "adverbial subordinator": ADVERBIAL_SUBORDINATOR,
    }
    rows = [
        {
            "property": label,
            "count": int(clauses.str.contains(pattern, regex=True).sum()),
            "share": float(clauses.str.contains(pattern, regex=True).mean()),
        }
        for label, pattern in patterns.items()
    ]

    determiners = clauses.apply(_classify_determiner).value_counts()
    rows.extend(
        {
            "property": f"subject: {class_name}",
            "count": int(count),
            "share": count / total if total else 0.0,
        }
        for class_name, count in determiners.items()
    )

    lengths = clauses.str.split().apply(len)
    rows.append(
        {
            "property": "median length (tokens)",
            "count": int(lengths.median()),
            "share": float("nan"),
        }
    )
    return pd.DataFrame(rows)


def _allocate(
    available: Mapping[str, int], total: int, minimum_each: int
) -> dict[str, int]:
    """Split `total` across strata, guaranteeing a floor for rare ones."""
    allocation = {key: min(minimum_each, count) for key, count in available.items()}
    remaining = total - sum(allocation.values())
    if remaining <= 0:
        return allocation

    headroom = {
        key: available[key] - allocation[key]
        for key in available
        if available[key] > allocation[key]
    }
    pool = sum(headroom.values())
    for key, spare in headroom.items():
        if pool <= 0:
            break
        extra = min(spare, round(remaining * spare / pool))
        allocation[key] += extra
    return allocation


def rejected_sample(
    evaluated: pd.DataFrame,
    size: int,
    seed: int,
    minimum_per_reason: int = 5,
) -> pd.DataFrame:
    """A blinded annotation sheet drawn from *rejected* instances.

    Survivor-only validation measures precision and leaves filter recall
    invisible: an over-conservative condition silently narrows the pool and
    distorts the construction profile that scopes the paper's claims. This draws
    a stratified sample of rejects so the rate of *correct rejection* can be
    estimated per condition.

    Stratified by reason code with a floor per stratum, so that rare reasons are
    represented rather than swamped by the frequent ones. Weight the resulting
    per-reason rates by the population counts to recover an overall figure.

    The annotator judges admissibility from the premise and hypothesis alone;
    the reason is held in a separate column that the blind copy should drop.
    """
    rejected = evaluated.loc[~evaluated["accepted"]]
    if rejected.empty:
        return pd.DataFrame(columns=pd.Index(REJECT_SHEET_COLUMNS))

    reasons = [str(value) for value in rejected["reason"]]
    available = Counter(reasons)
    allocation = _allocate(available, size, minimum_per_reason)

    rng = random.Random(seed)
    by_reason: dict[str, list[int]] = {}
    for position, reason in zip(rejected.index, reasons):
        by_reason.setdefault(reason, []).append(position)

    records: list[dict[str, object]] = []
    for reason, count in allocation.items():
        for position in rng.sample(
            by_reason[reason], min(count, len(by_reason[reason]))
        ):
            row = rejected.loc[position]
            records.append(
                {
                    "annotation_id": None,
                    "premise": row["premise"],
                    "hypothesis": row["hypothesis"],
                    "annotator_admissible": "",
                    "rejection_reason": reason,
                    "category": reason.split(":")[0],
                    "reason_population_count": available[reason],
                }
            )

    sample = pd.DataFrame(records, columns=pd.Index(REJECT_SHEET_COLUMNS))
    sample = sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    sample["annotation_id"] = range(len(sample))
    return sample


def validation_sample(
    frame: pd.DataFrame, size_per_variant: int, seed: int
) -> pd.DataFrame:
    """A blinded annotation sheet for human validation.

    One row per (item, premise variant), shuffled, with the by-construction gold
    label held in a separate column that the annotator's copy should drop. What
    comes back is the per-column accuracy figure the paper needs in order to
    claim its labels are correct rather than merely intended.
    """
    rng = random.Random(seed)
    records = []
    for variant in VARIANT_COLUMNS:
        pool = list(frame.index)
        chosen = rng.sample(pool, min(size_per_variant, len(pool)))
        for index in chosen:
            row = frame.loc[index]
            records.append(
                {
                    "annotation_id": None,
                    "sentence_pair_id": row["sentence_pair_id"],
                    "variant": variant,
                    "premise": row[variant],
                    "hypothesis": row["hypothesis"],
                    "annotator_label": "",
                    "expected_label": LABEL_BY_VARIANT[variant],
                }
            )

    sample = pd.DataFrame(records)
    sample = sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    sample["annotation_id"] = range(len(sample))
    return sample


def format_share(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:.2%}"
