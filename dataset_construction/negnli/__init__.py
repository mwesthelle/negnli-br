"""NegNLI-BR v2 construction pipeline.

Four eligibility conditions, lettered as in the paper's Section 4.2 and applied
in that order, followed by validation:

    (A) single predication    Is there exactly one negatable finite predicate?
                              `eligibility.check_negatability`
    (B) operators in scope    Will one `não` reverse exactly the nuclear
                              predication?  `eligibility.check_scope_safety`
    (C) the edit              Is the result well formed, and a pure insertion?
                              `negation.negate`, `placement_is_grammatical`,
                              `is_pure_insertion`
    (D) hypothesis dependence Does the hypothesis depend on what was reversed?
                              `screening.PredicateAnchoring`, `NliScreen`

    validation                Are the derived labels correct?
                              `reporting.validation_sample`

(D) is the condition that cannot be decided from the premise alone: syntactic
simplicity of a premise says nothing about a premise-hypothesis relation.
"""

from .analysis import Analysis, StanzaAnalyzer, Token
from .config import BuildConfig
from .eligibility import Decision, check_negatability, check_premise, check_scope_safety
from .negation import negate, placement_is_grammatical
from .pairing import Candidate, select_filler
from .pipeline import build_candidates, build_dataset, evaluate_eligibility
from .screening import NliScreen, PredicateAnchoring, build_nli_screen

__all__ = [
    "Analysis",
    "BuildConfig",
    "Candidate",
    "Decision",
    "NliScreen",
    "PredicateAnchoring",
    "StanzaAnalyzer",
    "Token",
    "build_candidates",
    "build_dataset",
    "build_nli_screen",
    "check_negatability",
    "check_premise",
    "check_scope_safety",
    "evaluate_eligibility",
    "negate",
    "placement_is_grammatical",
    "select_filler",
]
