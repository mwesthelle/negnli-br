"""Unit tests for every condition that does not need a parser or a model."""

from __future__ import annotations

import random

import pandas as pd
import pytest
from attrs import asdict

from negnli import text
from negnli.analysis import Analysis
from negnli.assembly import build_rows, check_debiasing, check_invariants, to_frame
from negnli.config import BuildConfig
from negnli.eligibility import check_negatability, check_premise, check_scope_safety
from negnli.negation import (
    has_enclitic_pronoun,
    is_pure_insertion,
    negate,
    placement_is_grammatical,
    preverbal_span,
)
from negnli.pairing import Candidate, filler_is_safe, select_filler, subject_lemma
from negnli.reporting import rejected_sample
from negnli.stats import sample_size_for_proportion
from negnli.screening import (
    ENTAILMENT,
    NON_ENTAILMENT,
    NliScreen,
    PredicateAnchoring,
)

from . import factories as fx

CONFIG = BuildConfig()


# --------------------------------------------------------------------------
# text
# --------------------------------------------------------------------------
class TestText:
    def test_normalisation_spaces_punctuation_and_adds_terminator(self):
        assert text.normalize_for_release("Um homem corre.") == "Um homem corre ."
        assert text.normalize_for_release("Ele, calmo") == "Ele , calmo ."

    def test_normalisation_keeps_intra_word_hyphens(self):
        assert "sentando-se" in text.normalize_for_release("Ele está sentando-se.")

    def test_normalisation_is_idempotent(self):
        once = text.normalize_for_release("Um homem, calmo, corre.")
        assert text.normalize_for_release(once) == once

    def test_join_clauses_lowercases_the_second(self):
        joined = text.join_clauses("Um homem corre", "Uma mulher salta", " , e ")
        assert joined == "Um homem corre , e uma mulher salta ."

    def test_jaccard_is_zero_for_disjoint_content(self):
        assert text.jaccard_overlap("gato preto", "avião azul") == 0.0

    def test_jaccard_is_one_for_identical_content(self):
        assert text.jaccard_overlap("gato preto", "gato preto") == 1.0


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
class TestAnalysis:
    def test_finite_chain_is_root_plus_auxiliaries(self):
        chain = {token.text for token in fx.SIMPLE_PROGRESSIVE.finite_chain}
        assert chain == {"correndo", "está"}

    def test_copula_is_detected(self):
        assert fx.COPULAR.has_copula
        assert not fx.SIMPLE_PROGRESSIVE.has_copula

    def test_deprel_base_strips_the_subtype(self):
        relcl = next(t for t in fx.RELATIVE_CLAUSE if t.deprel == "acl:relcl")
        assert relcl.deprel_base == "acl"

    def test_json_roundtrip_preserves_the_analysis(self):
        restored = Analysis.from_json(asdict(fx.SIMPLE_PROGRESSIVE))
        assert restored == fx.SIMPLE_PROGRESSIVE


# --------------------------------------------------------------------------
# (A) Single predication
# --------------------------------------------------------------------------
class TestNegatability:
    def test_accepts_a_simple_progressive(self):
        assert check_negatability(fx.SIMPLE_PROGRESSIVE, CONFIG).accepted

    def test_accepts_a_copular_clause(self):
        assert check_negatability(fx.COPULAR, CONFIG).accepted

    @pytest.mark.parametrize(
        "analysis, expected_reason",
        [
            (fx.RELATIVE_CLAUSE, "clausal_dependent:acl"),
            (fx.ADVERBIAL_CLAUSE, "clausal_dependent:advcl"),
            (fx.VERB_COORDINATION, "predicate_coordination"),
            (fx.ADJECTIVE_COORDINATION, "predicate_coordination"),
        ],
    )
    def test_rejects_multi_predication(self, analysis, expected_reason):
        decision = check_negatability(analysis, CONFIG)
        assert not decision.accepted
        assert decision.reason == expected_reason

    def test_admits_coordination_below_the_root(self):
        """A coordinated subject is still a single predication."""
        assert check_negatability(fx.SUBJECT_COORDINATION, CONFIG).accepted

    def test_rejects_a_multi_sentence_premise(self):
        """v1 decided on sentences[0] but negated the whole string."""
        two_sentences = Analysis(
            text=fx.SIMPLE_PROGRESSIVE.text,
            sentence_count=2,
            tokens=fx.SIMPLE_PROGRESSIVE.tokens,
        )
        assert check_negatability(two_sentences, CONFIG).reason == "multi_sentence"

    def test_rejects_a_failed_parse(self):
        assert check_negatability(None, CONFIG).reason == "parse_failed"

    def test_overt_subject_requirement_is_configurable(self):
        subjectless = fx.make_analysis(
            "Está chovendo",
            [
                ("Está", "estar", "AUX", "aux", 2),
                ("chovendo", "chover", "VERB", "root", 0),
            ],
        )
        assert check_negatability(subjectless, CONFIG).reason == "no_overt_subject"
        permissive = BuildConfig(require_overt_subject=False)
        assert check_negatability(subjectless, permissive).accepted


# --------------------------------------------------------------------------
# (B) Operators in scope
# --------------------------------------------------------------------------
class TestScopeSafety:
    def test_accepts_a_clause_with_no_operators(self):
        assert check_scope_safety(fx.SIMPLE_PROGRESSIVE).accepted

    def test_rejects_the_privative_sem(self):
        """v1's six-token blocklist missed `sem`; 0.8% of released items have it."""
        decision = check_scope_safety(fx.PRIVATIVE)
        assert decision.reason == "premise_privative:sem"

    def test_rejects_a_neg_raising_root(self):
        assert check_scope_safety(fx.NEG_RAISING_ROOT).reason == (
            "premise_neg_raising_root:achar"
        )

    def test_admits_a_plain_reporting_root(self):
        """Negating the matrix of a report is a sound reversal of what it asserts.

        Whether the item is usable depends on the hypothesis being about the
        report rather than its complement, which is a dependence question.
        """
        assert check_scope_safety(fx.REPORTING_ROOT).accepted

    def test_admits_a_modal_auxiliary(self):
        """`não pode q` expresses `¬◇q`, a sound reversal of `◇q`."""
        assert check_scope_safety(fx.MODAL_AUXILIARY).accepted

    def test_rejects_a_downward_entailing_quantifier(self):
        assert check_scope_safety(fx.FEW_SUBJECT).reason == (
            "premise_downward_entailing:pouco"
        )

    def test_rejects_a_negated_hypothesis(self):
        """v1 never inspected the hypothesis at all."""
        negated_hypothesis = fx.make_analysis(
            "O homem não corre",
            [
                ("O", "o", "DET", "det", 2),
                ("homem", "homem", "NOUN", "nsubj", 4),
                ("não", "não", "ADV", "advmod", 4),
                ("corre", "correr", "VERB", "root", 0),
            ],
        )
        decision = check_scope_safety(fx.SIMPLE_PROGRESSIVE, negated_hypothesis)
        assert decision.reason == "hypothesis_negation_adverb:não"

    def test_check_premise_short_circuits_on_condition_a(self):
        decision = check_premise(fx.VERB_COORDINATION, None, CONFIG)
        assert decision.reason == "predicate_coordination"


# --------------------------------------------------------------------------
# Negation placement
# --------------------------------------------------------------------------
class TestNegation:
    def test_inserts_before_the_auxiliary(self):
        assert negate(fx.SIMPLE_PROGRESSIVE) == "Um homem não está correndo"

    def test_inserts_before_the_copula(self):
        assert negate(fx.COPULAR) == "O homem não é feliz"

    def test_inserts_before_a_proclitic_pronoun(self):
        """`não se senta`, not `se não senta`."""
        assert negate(fx.PROCLITIC) == "O homem não se senta"

    def test_rejects_enclitic_sources(self):
        """`senta-se` -> `não se senta` is a relocation, not an insertion."""
        assert has_enclitic_pronoun(fx.ENCLITIC)
        assert negate(fx.ENCLITIC) is None

    def test_proclitic_source_is_not_flagged_as_enclitic(self):
        assert not has_enclitic_pronoun(fx.PROCLITIC)

    def test_intervention_is_a_pure_insertion(self):
        negated = negate(fx.SIMPLE_PROGRESSIVE)
        assert negated is not None
        assert is_pure_insertion(fx.SIMPLE_PROGRESSIVE.text, negated)

    def test_edit_identity_rejects_a_same_length_reordering(self):
        """A token count alone would accept this; edit identity does not."""
        assert not is_pure_insertion(
            "Um homem está correndo", "não Um homem correndo está"
        )

    def test_preverbal_span_stops_at_the_negation_point(self):
        assert preverbal_span(fx.SIMPLE_PROGRESSIVE) == "Um homem"

    @pytest.mark.parametrize(
        "bad",
        [
            "Os casarões não , apesar de antigos , possuem acessibilidade",
            "A macaxeira não também é chamada de mandioca",
            "As pessoas não ainda estão se curando",
            "uma menina não e vestindo um moletom",
        ],
    )
    def test_rejects_misplaced_cues(self, bad):
        assert not placement_is_grammatical(bad)

    @pytest.mark.parametrize(
        "good",
        [
            "Um homem não está correndo",
            # `não só ... mas também` and `não apenas ...` are correlatives.
            "Um homem não só corre mas também nada",
            "Um homem não apenas corre",
        ],
    )
    def test_accepts_well_formed_placements(self, good):
        assert placement_is_grammatical(good)


# --------------------------------------------------------------------------
# (D) Hypothesis dependence
# --------------------------------------------------------------------------
class TestPredicateAnchoring:
    anchoring = PredicateAnchoring()

    def test_accepts_a_hypothesis_about_the_negated_predicate(self):
        decision = self.anchoring(fx.SIMPLE_PROGRESSIVE, fx.ANCHORED_HYPOTHESIS)
        assert decision.accepted

    def test_rejects_a_hypothesis_outside_the_negation_scope(self):
        """The existential class: negating the predicate leaves H supported."""
        decision = self.anchoring(fx.SIMPLE_PROGRESSIVE, fx.EXISTENTIAL_HYPOTHESIS)
        assert decision.reason == "hypothesis_outside_negation_scope"

    def test_rejects_a_hypothesis_unrelated_to_the_predicate(self):
        decision = self.anchoring(fx.SIMPLE_PROGRESSIVE, fx.UNANCHORED_HYPOTHESIS)
        assert decision.reason == "hypothesis_not_predicate_anchored"

    def test_synonyms_rescue_a_paraphrased_predicate(self):
        paraphrase = fx.hypothesis(
            "Um homem corre",
            [
                ("Um", "um", "DET", "det", 2),
                ("homem", "homem", "NOUN", "nsubj", 3),
                ("corre", "trotar", "VERB", "root", 0),
            ],
        )
        strict = PredicateAnchoring()
        lenient = PredicateAnchoring(synonyms={"trotar": frozenset({"correr"})})
        assert not strict(fx.SIMPLE_PROGRESSIVE, paraphrase).accepted
        assert lenient(fx.SIMPLE_PROGRESSIVE, paraphrase).accepted


class TestNliScreen:
    @staticmethod
    def _model(responses):
        def model(premise, hypothesis):
            return responses[(premise, hypothesis)]

        return model

    def test_rejects_when_the_negation_does_not_break_the_entailment(self):
        screen = NliScreen(
            model=self._model(
                {
                    ("P", "H"): (ENTAILMENT, 0.99),
                    ("not P", "H"): (ENTAILMENT, 0.95),
                }
            )
        )
        assert screen("P", "not P", "H").reason == (
            "negation_does_not_break_entailment"
        )

    def test_rejects_when_the_source_entailment_does_not_hold(self):
        screen = NliScreen(
            model=self._model({("P", "H"): (NON_ENTAILMENT, 0.99)}),
        )
        assert screen("P", "not P", "H").reason == "nli_rejects_source_entailment"

    def test_accepts_a_low_confidence_abstention(self):
        screen = NliScreen(
            model=self._model(
                {
                    ("P", "H"): (ENTAILMENT, 0.51),
                    ("not P", "H"): (ENTAILMENT, 0.51),
                }
            )
        )
        assert screen("P", "not P", "H").accepted


# --------------------------------------------------------------------------
# Pairing
# --------------------------------------------------------------------------
def _candidate(premise, negated, hypothesis_text, subject):
    return Candidate(
        text=premise,
        negated_text=negated,
        hypothesis=hypothesis_text,
        subject_lemma=subject,
        source="test",
        analysis=fx.SIMPLE_PROGRESSIVE,
    )


class TestPairing:
    target = _candidate(
        "Um homem está correndo",
        "Um homem não está correndo",
        "Um homem corre",
        "homem",
    )

    def test_subject_lemma_reads_the_nsubj(self):
        assert subject_lemma(fx.SIMPLE_PROGRESSIVE) == "homem"

    def test_rejects_a_filler_with_the_same_subject(self):
        same_subject = _candidate(
            "Um homem está dormindo", "...", "irrelevante", "homem"
        )
        assert not filler_is_safe(same_subject, self.target, CONFIG)

    def test_rejects_a_filler_that_overlaps_the_hypothesis(self):
        """The v1 failure: an adjacent near-paraphrase entailing H."""
        overlapping = _candidate(
            "Um homem corre rapidamente", "...", "irrelevante", "pessoa"
        )
        assert not filler_is_safe(overlapping, self.target, CONFIG)

    def test_accepts_an_unrelated_filler(self):
        unrelated = _candidate(
            "Uma tartaruga atravessa a estrada", "...", "irrelevante", "tartaruga"
        )
        assert filler_is_safe(unrelated, self.target, CONFIG)

    def test_selection_is_reproducible_under_a_seed(self):
        pool = [
            self.target,
            _candidate("Uma tartaruga atravessa a estrada", "...", "x", "tartaruga"),
            _candidate("Um avião pousa no aeroporto", "...", "x", "avião"),
        ]
        first = select_filler(0, pool, CONFIG, random.Random(7))
        second = select_filler(0, pool, CONFIG, random.Random(7))
        assert first == second and first is not None

    def test_returns_none_when_nothing_is_safe(self):
        pool = [self.target, _candidate("Um homem corre", "...", "x", "homem")]
        assert select_filler(0, pool, CONFIG, random.Random(1)) is None


# --------------------------------------------------------------------------
# Assembly and invariants
# --------------------------------------------------------------------------
class TestAssembly:
    target = _candidate(
        "Um homem está correndo",
        "Um homem não está correndo",
        "Um homem corre",
        "homem",
    )
    filler = _candidate(
        "Uma tartaruga atravessa a estrada",
        "Uma tartaruga não atravessa a estrada",
        "irrelevante",
        "tartaruga",
    )

    def _frame(self):
        return to_frame(build_rows(self.target, self.filler, 0, CONFIG))

    def test_emits_two_rows_with_swapped_clause_order(self):
        frame = self._frame()
        assert len(frame) == 2
        assert set(frame["important_clause_position"]) == {"first", "second"}

    def test_bare_clauses_are_released_so_no_split_is_needed(self):
        frame = self._frame()
        assert frame.loc[0, "s1"] == self.target.text
        assert frame.loc[0, "s2"] == self.filler.text

    def test_important_and_unimportant_negate_different_clauses(self):
        row = self._frame().iloc[0]
        assert (
            row["premise_with_important_negation"]
            != row["premise_with_unimportant_negation"]
        )

    def test_valid_rows_pass_the_invariants(self):
        kept, dropped = check_invariants(self._frame())
        assert len(kept) == 2 and dropped.empty

    def test_invariants_drop_rather_than_abort(self):
        frame = self._frame()
        frame.loc[0, "premise_with_important_negation"] = "não não duplicado ."
        kept, dropped = check_invariants(frame)
        assert len(kept) == 1
        assert str(dropped.loc[0, "reason"]).startswith("cue_count")

    def test_debiasing_check_finds_nothing_wrong(self):
        assert check_debiasing(self._frame()).empty

    def test_debiasing_check_catches_a_broken_group(self):
        frame = self._frame()
        frame.loc[1, "important_clause_position"] = "first"
        assert check_debiasing(frame).loc[0, "reason"] == "positions_not_swapped"


# --------------------------------------------------------------------------
# Sampling for validation and for filter recall
# --------------------------------------------------------------------------
class TestSampleSize:
    def test_worst_case_is_the_largest(self):
        worst = sample_size_for_proportion(0.05, 0.95, 0.5)
        optimistic = sample_size_for_proportion(0.05, 0.95, 0.95)
        assert worst > optimistic
        assert worst == 385  # textbook value for +/-5% at 95%

    def test_narrower_interval_costs_more(self):
        assert sample_size_for_proportion(0.03) > sample_size_for_proportion(0.05)

    def test_finite_population_correction_shrinks_it(self):
        assert sample_size_for_proportion(
            0.05, population=500
        ) < sample_size_for_proportion(0.05)

    @pytest.mark.parametrize("bad", [0.0, 1.0, -0.1])
    def test_rejects_out_of_range_half_width(self, bad):
        with pytest.raises(ValueError):
            sample_size_for_proportion(bad)

    def test_config_derives_the_size(self):
        assert BuildConfig().validation_sample_size == sample_size_for_proportion(
            0.05, 0.95, 0.90
        )

    def test_override_bypasses_the_derivation(self):
        assert (
            BuildConfig(validation_sample_size_override=7).validation_sample_size == 7
        )


class TestRejectedSample:
    @staticmethod
    def _evaluated():
        reasons = ["clausal_dependent:acl"] * 40 + ["premise_privative:sem"] * 2
        return pd.DataFrame(
            {
                "premise": [f"premissa {i}" for i in range(len(reasons) + 3)],
                "hypothesis": [f"hipotese {i}" for i in range(len(reasons) + 3)],
                "accepted": [False] * len(reasons) + [True] * 3,
                "reason": reasons + ["accepted"] * 3,
            }
        )

    def test_draws_only_from_rejected_rows(self):
        sample = rejected_sample(self._evaluated(), size=10, seed=0)
        assert "accepted" not in set(sample["rejection_reason"])

    def test_rare_reasons_are_represented(self):
        """Without a floor, a 2-item reason is swamped by a 40-item one."""
        sample = rejected_sample(self._evaluated(), size=10, seed=0)
        assert "premise_privative:sem" in set(sample["rejection_reason"])

    def test_does_not_oversample_a_small_stratum(self):
        sample = rejected_sample(self._evaluated(), size=30, seed=0)
        privative = sample[sample["rejection_reason"] == "premise_privative:sem"]
        assert len(privative) <= 2

    def test_is_blinded_and_carries_population_counts(self):
        sample = rejected_sample(self._evaluated(), size=10, seed=0)
        assert (sample["annotator_admissible"] == "").all()
        acl = sample[sample["category"] == "clausal_dependent"]
        assert (acl["reason_population_count"] == 40).all()

    def test_empty_when_nothing_was_rejected(self):
        frame = self._evaluated()
        frame["accepted"] = True
        assert rejected_sample(frame, size=10, seed=0).empty
