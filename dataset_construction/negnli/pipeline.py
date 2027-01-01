"""The two long loops, so the notebook stays readable.

`evaluate_eligibility` runs conditions (A)-(D) over the source instances and
returns one row per instance with its decision, its reason, and its negated premise. Nothing
is filtered away silently: the returned frame has the same length as the input,
which is what makes the selectivity and rejection tables possible.

`build_dataset` runs the pairing and assembly pass over the accepted instances.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Protocol, TypeVar

from attrs import define
import pandas as pd

from .analysis import Analyzer
from .assembly import Row, build_rows, to_frame
from .config import BuildConfig
from .eligibility import check_premise
from .negation import has_enclitic_pronoun, negate, placement_is_grammatical
from .pairing import Candidate, select_filler, subject_lemma
from .screening import NliScreen, PredicateAnchoring

ItemT = TypeVar("ItemT")


class ProgressBar(Protocol[ItemT]):
    """A `tqdm`-shaped wrapper: takes an iterable and a total, yields it back.

    Declared with an explicit `TypeVar` rather than PEP 695 syntax so the package
    stays importable below 3.12 — the test suite runs anywhere.
    """

    def __call__(
        self, iterable: Iterable[ItemT], total: int = ...
    ) -> Iterable[ItemT]: ...


@define(frozen=True)
class EligibilityOutcome:
    accepted: bool
    reason: str
    negated_premise: str | None


def evaluate_instance(
    premise: str,
    hypothesis: str,
    analyzer: Analyzer,
    config: BuildConfig,
    anchoring: PredicateAnchoring,
    nli_screen: NliScreen | None,
) -> EligibilityOutcome:
    """Conditions (A), (B), (C) the edit, then (D), for one instance."""
    premise_analysis = analyzer(premise)
    hypothesis_analysis = analyzer(hypothesis)

    decision = check_premise(premise_analysis, hypothesis_analysis, config)
    if not decision.accepted:
        return EligibilityOutcome(False, decision.reason, None)
    assert premise_analysis is not None and hypothesis_analysis is not None

    # Checked before negating so that the rejection is attributable: `negate`
    # also returns None here, but that reason code is shared with genuine parse
    # failures, and the enclisis count is reported separately.
    if has_enclitic_pronoun(premise_analysis):
        return EligibilityOutcome(False, "enclitic_clitic", None)

    negated = negate(premise_analysis)
    if negated is None:
        return EligibilityOutcome(False, "no_locatable_finite_verb", None)
    if not placement_is_grammatical(negated):
        return EligibilityOutcome(False, "ungrammatical_negation_placement", None)

    if config.require_predicate_anchoring:
        anchored = anchoring(premise_analysis, hypothesis_analysis)
        if not anchored.accepted:
            return EligibilityOutcome(False, anchored.reason, None)

    if nli_screen is not None and config.nli_screen_enabled:
        screened = nli_screen(premise, negated, hypothesis)
        if not screened.accepted:
            return EligibilityOutcome(False, screened.reason, None)

    return EligibilityOutcome(True, "accepted", negated)


def _text_column(frame: pd.DataFrame, name: str) -> list[str]:
    """Read one column out as plain strings.

    Preferred over `itertuples`, whose element type is `tuple[Any, ...]` — the
    attribute access reads nicely but is invisible to a type checker.
    """
    return [str(value) for value in frame[name]]


def evaluate_eligibility(
    instances: pd.DataFrame,
    analyzer: Analyzer,
    config: BuildConfig,
    anchoring: PredicateAnchoring | None = None,
    nli_screen: NliScreen | None = None,
    progress: ProgressBar[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Run conditions (A)-(D) over every instance; one row per input row."""
    anchoring = anchoring or PredicateAnchoring()
    pairs = list(
        zip(_text_column(instances, "premise"), _text_column(instances, "hypothesis"))
    )
    tracked: Iterable[tuple[str, str]] = (
        pairs if progress is None else progress(pairs, total=len(pairs))
    )

    outcomes = [
        evaluate_instance(premise, hypothesis, analyzer, config, anchoring, nli_screen)
        for premise, hypothesis in tracked
    ]

    return instances.assign(
        accepted=[outcome.accepted for outcome in outcomes],
        reason=[outcome.reason for outcome in outcomes],
        # A Series rather than a bare list: the column is nullable (rejected
        # instances have no negated premise), which a plain list cannot express.
        negated_premise=pd.Series(
            [outcome.negated_premise for outcome in outcomes],
            index=instances.index,
            dtype="object",
        ),
    )


def build_candidates(accepted: pd.DataFrame, analyzer: Analyzer) -> list[Candidate]:
    """Turn accepted instances into the records the pairing step consumes."""
    candidates: list[Candidate] = []
    rows = zip(
        _text_column(accepted, "premise"),
        _text_column(accepted, "negated_premise"),
        _text_column(accepted, "hypothesis"),
        _text_column(accepted, "source"),
    )
    for premise, negated_premise, hypothesis, source in rows:
        analysis = analyzer(premise)
        if analysis is None:
            continue
        candidates.append(
            Candidate(
                text=premise,
                negated_text=negated_premise,
                hypothesis=hypothesis,
                subject_lemma=subject_lemma(analysis),
                source=source,
                analysis=analysis,
            )
        )
    return candidates


def build_dataset(
    candidates: list[Candidate],
    config: BuildConfig,
    nli_screen: NliScreen | None = None,
) -> tuple[pd.DataFrame, int]:
    """Pair every candidate with a safe filler and emit both debiased rows.

    Returns the row frame and the number of candidates for which no safe filler
    could be found.
    """
    rng = random.Random(config.random_seed)
    rows: list[Row] = []
    unpaired = 0

    for position in range(len(candidates)):
        filler_position = select_filler(position, candidates, config, rng, nli_screen)
        if filler_position is None:
            unpaired += 1
            continue
        rows.extend(
            build_rows(
                target=candidates[position],
                filler=candidates[filler_position],
                base_id=len(rows) // 2,
                config=config,
            )
        )

    return to_frame(rows), unpaired
