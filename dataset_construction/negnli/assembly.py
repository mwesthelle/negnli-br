"""Building the released rows, and checking them.

Each accepted item becomes two rows (clause order swapped, for position
debiasing), each carrying three premise variants over one hypothesis.

The released schema keeps the bare clauses and an explicit clause index, so no
consumer ever has to split on the ` , e ` connector — which in v1 was the only
handle available and was ambiguous for 46 rows.

Invariants are enforced as *filters* that return the offending rows with a
reason, not as `assert`s. A single malformed item should cost one item, not the
whole build.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from attrs import asdict, define

from .config import BuildConfig
from .negation import NEGATION_CUE, is_pure_insertion
from .pairing import Candidate
from .text import join_clauses

VARIANT_COLUMNS = (
    "premise_without_negation",
    "premise_with_important_negation",
    "premise_with_unimportant_negation",
)

LABEL_BY_VARIANT = {
    "premise_without_negation": "entailment",
    "premise_with_important_negation": "non_entailment",
    "premise_with_unimportant_negation": "entailment",
}


@define(frozen=True)
class Row:
    """One released row."""

    base_id: int
    premise_without_negation: str
    premise_with_important_negation: str
    premise_with_unimportant_negation: str
    hypothesis: str
    s1: str
    s2: str
    s1_negated: str
    s2_negated: str
    important_clause_position: str
    s1_source: str
    s2_source: str


def build_rows(
    target: Candidate, filler: Candidate, base_id: int, config: BuildConfig
) -> list[Row]:
    """The two position-debiased rows for one (S1, S2, H) item."""
    connector = config.clause_connector

    def row(first_is_target: bool) -> Row:
        if first_is_target:
            without = join_clauses(target.text, filler.text, connector)
            important = join_clauses(target.negated_text, filler.text, connector)
            unimportant = join_clauses(target.text, filler.negated_text, connector)
            position = "first"
        else:
            without = join_clauses(filler.text, target.text, connector)
            important = join_clauses(filler.text, target.negated_text, connector)
            unimportant = join_clauses(filler.negated_text, target.text, connector)
            position = "second"

        return Row(
            base_id=base_id,
            premise_without_negation=without,
            premise_with_important_negation=important,
            premise_with_unimportant_negation=unimportant,
            hypothesis=target.hypothesis,
            s1=target.text,
            s2=filler.text,
            s1_negated=target.negated_text,
            s2_negated=filler.negated_text,
            important_clause_position=position,
            s1_source=target.source,
            s2_source=filler.source,
        )

    return [row(first_is_target=True), row(first_is_target=False)]


def to_frame(rows: Sequence[Row]) -> pd.DataFrame:
    frame = pd.DataFrame([asdict(row) for row in rows])
    frame.insert(0, "sentence_pair_id", list(range(len(frame))))
    return frame


# --------------------------------------------------------------------------
# Invariants, as filters
# --------------------------------------------------------------------------
def _count_cue(text: str) -> int:
    return text.split().count(NEGATION_CUE)


def check_invariants(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `frame` into (kept, dropped); dropped rows carry a `reason` column."""
    reasons = [
        _first_violation(
            base=str(base),
            important=str(important),
            unimportant=str(unimportant),
            s1=str(s1),
            s2=str(s2),
            s1_negated=str(s1_negated),
            s2_negated=str(s2_negated),
        )
        for base, important, unimportant, s1, s2, s1_negated, s2_negated in zip(
            frame["premise_without_negation"],
            frame["premise_with_important_negation"],
            frame["premise_with_unimportant_negation"],
            frame["s1"],
            frame["s2"],
            frame["s1_negated"],
            frame["s2_negated"],
        )
    ]

    violated = [reason is not None for reason in reasons]
    kept = frame.loc[[not flag for flag in violated]].reset_index(drop=True)
    dropped = frame.loc[violated].reset_index(drop=True)
    dropped["reason"] = [reason for reason in reasons if reason is not None]
    return kept, dropped


def _first_violation(
    *,
    base: str,
    important: str,
    unimportant: str,
    s1: str,
    s2: str,
    s1_negated: str,
    s2_negated: str,
) -> str | None:
    if _count_cue(base) != 0:
        return "cue_in_base_premise"

    # I2, checked by edit identity on the bare clauses. A token-count comparison
    # is necessary but not sufficient — it survives reordering or substitution —
    # and whitespace splitting is not Portuguese tokenisation.
    for clause, negated_clause, label in (
        (s1, s1_negated, "s1"),
        (s2, s2_negated, "s2"),
    ):
        if not is_pure_insertion(clause, negated_clause):
            return f"not_pure_insertion:{label}"

    for column, variant in (
        ("premise_with_important_negation", important),
        ("premise_with_unimportant_negation", unimportant),
    ):
        if _count_cue(variant) != 1:
            return f"cue_count:{column}"

    if important == base or unimportant == base:
        return "variant_identical_to_base"

    if important == unimportant:
        return "important_and_unimportant_identical"

    if s1 == s2:
        return "filler_identical_to_source"

    return None


def check_debiasing(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the `base_id` groups that are not a clean order swap."""
    broken: list[dict[str, object]] = []
    for base_id, group in frame.groupby("base_id"):
        if len(group) != 2:
            broken.append({"base_id": base_id, "reason": "group_size"})
        elif set(group["important_clause_position"]) != {"first", "second"}:
            broken.append({"base_id": base_id, "reason": "positions_not_swapped"})
        elif group["s1"].nunique() != 1 or group["s2"].nunique() != 1:
            broken.append({"base_id": base_id, "reason": "clauses_differ"})
    return pd.DataFrame(broken, columns=pd.Index(["base_id", "reason"]))
