"""Choosing the filler clause S2.

The augmented premise is `S1 ∧ S2`, and the important-negation variant is
`¬S1 ∧ S2`. That is Non-entailment only if `S2 ⊭ H`. v1 walked forward from each
row to the next premise with a different subject — which the paper described as
"randomly sampling other unrelated premises" — and applied no check that the
filler was unrelated to the hypothesis. Adjacent source rows are often near
paraphrases, so some fillers entailed the hypothesis outright.

Here selection is actually random (seeded), and every candidate must clear:

* a different subject lemma from S1;
* content-word overlap with H below `max_filler_hypothesis_overlap`;
* content-word overlap with S1 below `max_filler_premise_overlap`;
* the NLI screen on `(S2, H)`, when enabled.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from attrs import define

from .analysis import Analysis
from .config import BuildConfig
from .screening import ENTAILMENT, NliScreen
from .text import jaccard_overlap


@define(frozen=True)
class Candidate:
    """One eligible premise, as seen by the pairing step."""

    text: str
    negated_text: str
    hypothesis: str
    subject_lemma: str
    source: str
    analysis: Analysis


def subject_lemma(analysis: Analysis) -> str:
    """Lemma of the clause's subject, used to forbid same-subject pairings."""
    for token in analysis:
        if token.deprel_base == "nsubj":
            return token.lemma.lower()
    return ""


def filler_is_safe(
    filler: Candidate,
    target: Candidate,
    config: BuildConfig,
    nli_screen: NliScreen | None = None,
) -> bool:
    """Whether `filler` can serve as S2 for `target` without breaking the label."""
    if filler.subject_lemma and filler.subject_lemma == target.subject_lemma:
        return False
    if jaccard_overlap(filler.text, target.hypothesis) >= (
        config.max_filler_hypothesis_overlap
    ):
        return False
    if jaccard_overlap(filler.text, target.text) >= config.max_filler_premise_overlap:
        return False
    if nli_screen is not None:
        label, confidence = nli_screen.model(filler.text, target.hypothesis)
        if label == ENTAILMENT and confidence >= nli_screen.minimum_confidence:
            return False
    return True


def select_filler(
    position: int,
    candidates: Sequence[Candidate],
    config: BuildConfig,
    rng: random.Random,
    nli_screen: NliScreen | None = None,
) -> int | None:
    """Index of a safe filler for `candidates[position]`, or None if none found.

    Draws without replacement from a random sample of the pool rather than
    scanning neighbours, so the procedure matches the description in the paper
    and cannot inherit source-file ordering.
    """
    pool_size = min(config.pairing_candidate_pool, len(candidates) - 1)
    if pool_size <= 0:
        return None

    other_positions = [index for index in range(len(candidates)) if index != position]
    for index in rng.sample(other_positions, pool_size):
        if filler_is_safe(candidates[index], candidates[position], config, nli_screen):
            return index
    return None
