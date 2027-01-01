"""(D) hypothesis dependence: does the negation break the entailment?

This stage does not exist in v1, and it is the one that addresses the deepest
flaw in the published pipeline. Syntactic simplicity of the premise cannot decide
whether `¬P ⊭ H`, because that is a relation between premise *and* hypothesis.
Negation only touches the asserted proposition; subject-NP modifiers, restrictive
relatives and existential presuppositions project straight through it. In the
released v1 data, 11.9% of hypotheses are existential (`Há uma árvore imponente
em um campo agrícola`), and for those the gold Non-entailment label is often
simply wrong.

Two screens, in increasing cost:

1. `PredicateAnchoring` — no model required. Flags an item when the hypothesis
   does not appear to depend on material the negation reaches. A screen, not
   a semantic criterion: the pre-cue/post-cue split is orthographic, and
   lexical overlap establishes neither dependence nor its absence.
2. `NliScreen` — optional model-based check on `(P, H)` and `(¬P, H)`. Used
   strictly as a filter, never as a label source. Note that it affects
   precision as well as recall: a false accept, including an abstention on an
   item the model should have rejected, leaves a bad item in the release.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol, cast

from attrs import define

from .analysis import Analysis
from .config import BuildConfig
from .eligibility import Decision
from .lexicon import content_lemmas
from .negation import predicate_tokens

if TYPE_CHECKING:
    import transformers

ENTAILMENT = "entailment"
NON_ENTAILMENT = "non_entailment"
UNKNOWN = "unknown"


# --------------------------------------------------------------------------
# 1. Predicate anchoring (deterministic)
# --------------------------------------------------------------------------
@define(frozen=True)
class PredicateAnchoring:
    """Require the hypothesis to depend on the negated predicate.

    Two rules, both aimed at the failure documented in the audit:

    * `hypothesis_outside_negation_scope` — every content lemma of the
      hypothesis is already available from the pre-cue span, so the negation
      is unlikely to remove the hypothesis's support. Unlikely, not certain:
      fronted adjuncts and preverbal objects land in that span but are within
      the cue's scope.
    * `hypothesis_not_predicate_anchored` — no content lemma of the predicate
      appears in the hypothesis at all, so the hypothesis is about something the
      negation does not touch.

    `synonyms` lets a project supply lemma equivalences (`higienizar` ~ `limpar`)
    without pulling in an embedding model.
    """

    synonyms: Mapping[str, frozenset[str]] | None = None

    def _expand(self, lemmas: frozenset[str]) -> frozenset[str]:
        if not self.synonyms:
            return lemmas
        expanded = set(lemmas)
        for lemma in lemmas:
            expanded |= set(self.synonyms.get(lemma, ()))
        return frozenset(expanded)

    def __call__(self, premise: Analysis, hypothesis: Analysis) -> Decision:
        hypothesis_lemmas = self._expand(content_lemmas(hypothesis))
        if not hypothesis_lemmas:
            return Decision.reject("hypothesis_has_no_content")

        predicate_lemmas = self._expand(content_lemmas(predicate_tokens(premise)))
        target = premise.finite_chain[0] if premise.finite_chain else None
        preverbal = premise.tokens_before(target.index) if target is not None else ()
        preverbal_lemmas = self._expand(content_lemmas(preverbal))

        if hypothesis_lemmas <= preverbal_lemmas:
            return Decision.reject("hypothesis_outside_negation_scope")
        if not (hypothesis_lemmas & predicate_lemmas):
            return Decision.reject("hypothesis_not_predicate_anchored")
        return Decision.accept()


# --------------------------------------------------------------------------
# 2. Model-based NLI screen (optional)
# --------------------------------------------------------------------------
class NliModel(Protocol):
    """Predicts a binary NLI label with a confidence."""

    def __call__(self, premise: str, hypothesis: str) -> tuple[str, float]: ...


class NullNliModel:
    """Stand-in used when the screen is disabled; abstains on everything."""

    def __call__(self, premise: str, hypothesis: str) -> tuple[str, float]:
        return UNKNOWN, 0.0


class TransformersNliModel:
    """Wraps a HuggingFace zero-shot/XNLI checkpoint; loads lazily."""

    def __init__(self, model_name: str, device: int | None = None) -> None:
        self.model_name = model_name
        self.device = device
        self._pipeline: transformers.TextClassificationPipeline | None = None

    def _ensure_pipeline(self) -> transformers.TextClassificationPipeline:
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline(
                "text-classification",
                model=self.model_name,
                device=self.device,
                top_k=None,
            )
        return self._pipeline

    def __call__(self, premise: str, hypothesis: str) -> tuple[str, float]:
        predicted = self._ensure_pipeline()({"text": premise, "text_pair": hypothesis})
        # With `top_k=None` some versions nest the scores one level deep.
        first = predicted[0] if predicted else None
        scores = (
            first
            if isinstance(first, list)
            else cast("list[transformers.ClassificationScore]", predicted)
        )

        by_label = {item["label"].lower(): item["score"] for item in scores}
        entailment = by_label.get("entailment", 0.0)
        non_entailment = sum(
            score for label, score in by_label.items() if label != "entailment"
        )
        if entailment >= non_entailment:
            return ENTAILMENT, entailment
        return NON_ENTAILMENT, non_entailment


@define(frozen=True)
class NliScreen:
    """Keep an item only if the model agrees with the by-construction labels.

    Checks the two claims the construction asserts:

        (P, H)  should be entailment
        (¬P, H) should be non-entailment

    Abstentions (confidence below `minimum_confidence`) are accepted, so an
    unavailable or unconfident model never silently drops the dataset — at the
    cost of admitting items it should have rejected. Calibrate the threshold
    against human judgements and report both error directions.
    """

    model: NliModel
    minimum_confidence: float = 0.70

    def __call__(self, premise: str, negated_premise: str, hypothesis: str) -> Decision:
        label, confidence = self.model(premise, hypothesis)
        if label == NON_ENTAILMENT and confidence >= self.minimum_confidence:
            return Decision.reject("nli_rejects_source_entailment")

        label, confidence = self.model(negated_premise, hypothesis)
        if label == ENTAILMENT and confidence >= self.minimum_confidence:
            return Decision.reject("negation_does_not_break_entailment")

        return Decision.accept()


def build_nli_screen(config: BuildConfig) -> NliScreen:
    """Construct the screen described by `config`, without loading a model early."""
    model: NliModel
    if config.nli_screen_enabled:
        model = TransformersNliModel(config.nli_model_name)
    else:
        model = NullNliModel()
    return NliScreen(model=model, minimum_confidence=config.nli_minimum_confidence)
