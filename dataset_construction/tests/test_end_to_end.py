"""End-to-end run of the pipeline against a stub analyzer.

Exercises the same call sequence the notebook uses — eligibility, pairing,
assembly, invariants, reporting — with a lookup-table "parser", so the wiring is
covered without Stanza, a model download, or the network.
"""

from __future__ import annotations

import pandas as pd
import pytest

from negnli.assembly import check_debiasing, check_invariants
from negnli.config import BuildConfig
from negnli.pipeline import build_candidates, build_dataset, evaluate_eligibility
from negnli.reporting import (
    construction_profile,
    rejection_histogram,
    selectivity_table,
    validation_sample,
)

from .factories import make_analysis

CONFIG = BuildConfig(
    pairing_candidate_pool=8,
    validation_sample_size_override=2,
    reject_sample_size=1,
    reject_sample_minimum_per_reason=1,
)


def _clause(text, subject, subject_lemma, aux, verb, verb_lemma):
    return make_analysis(
        text,
        [
            (text.split()[0], "um", "DET", "det", 2),
            (subject, subject_lemma, "NOUN", "nsubj", 4),
            (aux, "estar", "AUX", "aux", 4),
            (verb, verb_lemma, "VERB", "root", 0),
        ],
    )


ELIGIBLE = {
    "Um homem está correndo": ("homem", "homem", "está", "correndo", "correr"),
    "Uma mulher está nadando": ("mulher", "mulher", "está", "nadando", "nadar"),
    "Um cachorro está latindo": ("cachorro", "cachorro", "está", "latindo", "latir"),
    "Uma tartaruga está dormindo": (
        "tartaruga",
        "tartaruga",
        "está",
        "dormindo",
        "dormir",
    ),
}

HYPOTHESES = {
    "Um homem corre": ("homem", "homem", "correr"),
    "Uma mulher nada": ("mulher", "mulher", "nadar"),
    "Um cachorro late": ("cachorro", "cachorro", "latir"),
    "Uma tartaruga dorme": ("tartaruga", "tartaruga", "dormir"),
}

# One instance that condition (B) must reject, so the histogram is non-trivial.
REJECTED_PREMISE = "Um homem sem camisa está correndo"


def stub_analyzer(text: str):
    if text in ELIGIBLE:
        subject, lemma, aux, verb, verb_lemma = ELIGIBLE[text]
        return _clause(text, subject, lemma, aux, verb, verb_lemma)
    if text in HYPOTHESES:
        subject, lemma, verb_lemma = HYPOTHESES[text]
        return make_analysis(
            text,
            [
                (text.split()[0], "um", "DET", "det", 2),
                (subject, lemma, "NOUN", "nsubj", 3),
                (text.split()[2], verb_lemma, "VERB", "root", 0),
            ],
        )
    if text == REJECTED_PREMISE:
        return make_analysis(
            text,
            [
                ("Um", "um", "DET", "det", 2),
                ("homem", "homem", "NOUN", "nsubj", 6),
                ("sem", "sem", "ADP", "case", 4),
                ("camisa", "camisa", "NOUN", "nmod", 2),
                ("está", "estar", "AUX", "aux", 6),
                ("correndo", "correr", "VERB", "root", 0),
            ],
        )
    return None


@pytest.fixture
def instances() -> pd.DataFrame:
    pairs = list(zip(ELIGIBLE, HYPOTHESES))
    pairs.append((REJECTED_PREMISE, "Um homem corre"))
    return pd.DataFrame(
        {
            "premise": [premise for premise, _ in pairs],
            "hypothesis": [hypothesis for _, hypothesis in pairs],
            "entailment_judgment": 1,
            "source": "test",
        }
    )


@pytest.fixture
def evaluated(instances) -> pd.DataFrame:
    return evaluate_eligibility(instances, stub_analyzer, CONFIG)


class TestEligibilityPass:
    def test_returns_one_row_per_input(self, instances, evaluated):
        assert len(evaluated) == len(instances)

    def test_accepts_the_eligible_instances(self, evaluated):
        assert evaluated["accepted"].sum() == len(ELIGIBLE)

    def test_records_why_the_privative_instance_was_rejected(self, evaluated):
        rejected = evaluated[~evaluated["accepted"]]
        assert list(rejected["reason"]) == ["premise_privative:sem"]

    def test_negated_premises_are_produced_for_accepted_rows(self, evaluated):
        accepted = evaluated[evaluated["accepted"]]
        assert (accepted["negated_premise"].str.contains("não ")).all()


class TestBuild:
    @pytest.fixture
    def built(self, evaluated):
        accepted = evaluated[evaluated["accepted"]].reset_index(drop=True)
        candidates = build_candidates(accepted, stub_analyzer)
        return build_dataset(candidates, CONFIG)

    def test_emits_two_rows_per_paired_item(self, built):
        frame, unpaired = built
        assert len(frame) == 2 * (len(ELIGIBLE) - unpaired)

    def test_every_row_satisfies_the_invariants(self, built):
        frame, _ = built
        kept, dropped = check_invariants(frame)
        assert dropped.empty and len(kept) == len(frame)

    def test_debiasing_is_intact(self, built):
        frame, _ = built
        assert check_debiasing(frame).empty

    def test_ids_are_unique_and_sequential(self, built):
        frame, _ = built
        assert list(frame["sentence_pair_id"]) == list(range(len(frame)))


class TestReporting:
    def test_selectivity_table_accounts_for_every_drop(self, instances, evaluated):
        table = selectivity_table(
            [("source", len(instances)), ("eligible", int(evaluated["accepted"].sum()))]
        )
        assert table.loc[1, "dropped"] == len(instances) - len(ELIGIBLE)

    def test_rejection_histogram_reports_categories(self, evaluated):
        histogram = rejection_histogram(evaluated["reason"])
        assert histogram.loc[0, "category"] == "premise_privative"

    def test_construction_profile_covers_the_surviving_clauses(self, evaluated):
        accepted = evaluated[evaluated["accepted"]]
        profile = construction_profile(accepted["premise"])
        progressive = profile.set_index("property").loc[
            "present progressive (está V-ndo)", "share"
        ]
        assert progressive == 1.0

    def test_validation_sample_is_blinded_and_shuffled(self, evaluated):
        accepted = evaluated[evaluated["accepted"]].reset_index(drop=True)
        candidates = build_candidates(accepted, stub_analyzer)
        frame, _ = build_dataset(candidates, CONFIG)
        sample = validation_sample(frame, CONFIG.validation_sample_size, seed=0)
        assert (sample["annotator_label"] == "").all()
        assert set(sample["variant"].unique()) == {
            "premise_without_negation",
            "premise_with_important_negation",
            "premise_with_unimportant_negation",
        }
