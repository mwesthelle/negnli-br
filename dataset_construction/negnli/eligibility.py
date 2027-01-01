"""Conditions (A) single predication and (B) operators in scope.

(A) asks whether the premise contains exactly one negatable finite predicate,
decided on the dependency parse alone. A constituency test cannot express it:
`[S [NP] [VP]]` is the root configuration of nearly every declarative sentence,
so it admits relative clauses, appositives and coordinated clauses, and it ties
eligibility to one parser's node labels.

(B) asks whether inserting one `não` will reverse exactly the nuclear
predication. That is a lexical question about operators in scope, and no
syntactic test decides it.

Both return a `Decision` carrying a *reason*, never a bare boolean, so the build
can report a rejection histogram rather than a single surviving count.
"""

from __future__ import annotations

from attrs import define

from .analysis import Analysis
from .config import BuildConfig
from .lexicon import scope_violations

CLAUSAL_DEPRELS = frozenset(
    {
        "advcl",
        "acl",
        "ccomp",
        "xcomp",
        "csubj",
        "parataxis",
        "appos",
        "dislocated",
        "orphan",
        "list",
    }
)
"""Dependency relations that introduce a second predication or parenthetical.

`acl` covers `acl:relcl`; `advcl` covers the `enquanto`/`quando` clauses that v1
admitted at 3.9%.
"""


@define(frozen=True)
class Decision:
    """Outcome of one eligibility condition."""

    accepted: bool
    reason: str

    @classmethod
    def accept(cls) -> Decision:
        return cls(accepted=True, reason="accepted")

    @classmethod
    def reject(cls, reason: str) -> Decision:
        return cls(accepted=False, reason=reason)


def check_negatability(analysis: Analysis | None, config: BuildConfig) -> Decision:
    """(A): exactly one finite predicate, no embedded or coordinated clause."""
    if analysis is None:
        return Decision.reject("parse_failed")

    if analysis.sentence_count != 1:
        # v1 decided eligibility on doc.sentences[0] but negated the whole
        # string, so a two-sentence premise with a simple first sentence passed.
        return Decision.reject("multi_sentence")

    root = analysis.root
    if root is None:
        return Decision.reject("no_root")

    if root.upos not in ("VERB", "AUX") and not analysis.has_copula:
        return Decision.reject("non_verbal_root")

    for token in analysis:
        if token.deprel_base in CLAUSAL_DEPRELS:
            return Decision.reject(f"clausal_dependent:{token.deprel_base}")
        # Predicate-level coordination is a property of the *head*, not of the
        # conjunct's part of speech. Under UD the non-verbal predicate heads a
        # copular clause, so in `O homem está cansado e doente` the second
        # predication is an ADJ conjunct of the root. Coordination below the root
        # — a coordinated subject — leaves one predication and is admitted.
        if token.deprel_base == "conj" and token.head == root.index:
            return Decision.reject("predicate_coordination")

    finite_indices = {token.index for token in analysis.finite_chain}
    stray_verbs = [
        token
        for token in analysis
        if token.upos == "VERB" and token.index not in finite_indices
    ]
    if stray_verbs:
        return Decision.reject("extra_verb")

    if config.require_overt_subject and not analysis.has_overt_subject:
        return Decision.reject("no_overt_subject")

    return Decision.accept()


def check_scope_safety(
    premise: Analysis, hypothesis: Analysis | None = None
) -> Decision:
    """(B): no operator that would make one `não` non-truth-flipping.

    The hypothesis is checked too. v1 filtered negation cues out of the premise
    but never looked at the hypothesis, leaving 1.6% of released items with a
    negated hypothesis.
    """
    violations = scope_violations(premise, role="premise")
    if hypothesis is not None:
        violations.extend(scope_violations(hypothesis, role="hypothesis"))
    if violations:
        return Decision.reject(violations[0])
    return Decision.accept()


def check_premise(
    premise: Analysis | None,
    hypothesis: Analysis | None,
    config: BuildConfig,
) -> Decision:
    """(A) then (B), short-circuiting on the first rejection."""
    negatability = check_negatability(premise, config)
    if not negatability.accepted:
        return negatability
    assert premise is not None  # narrowed by check_negatability
    return check_scope_safety(premise, hypothesis)
