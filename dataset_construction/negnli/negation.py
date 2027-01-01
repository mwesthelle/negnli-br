"""Inserting `não`, and checking that it landed somewhere grammatical.

Placement is decided from the dependency parse: the target is the leftmost
element of the finite chain (root plus its auxiliary and copular dependents),
moved left over an *already-proclitic* pronoun so that `O homem se senta` negates
as `O homem não se senta` rather than `O homem se não senta`.

This module implements the insertion-only clitic policy described under "Policy
decisions taken before building" in `syntactic_filtering_method.md`: the
intervention is a single string edit and nothing else. Enclitic sources are
therefore rejected rather than transformed, because negation triggers proclisis
and `senta-se` -> `não se senta` relocates a clitic instead of inserting a token.

Word-order and minimality checks are *filters* (`placement_is_grammatical`,
`is_pure_insertion`), not assertions: a bad item is dropped with a reason rather
than aborting the build, and a misplaced cue is never repaired — a repair moves
the insertion point away from the one the parse identified, which changes what
was negated.
"""

from __future__ import annotations

import re

from .analysis import Analysis, Token

NEGATION_CUE = "não"

PROCLITIC_DEPRELS = frozenset({"expl", "obj", "iobj"})

UNGRAMMATICAL_PLACEMENT = re.compile(r"\bnão\s+(?:,|e\b|também\b|ainda\b|já\b|nunca\b)")
"""`não` immediately followed by a comma, a coordinator, or a pre-verbal adverb.

Portuguese orders these the other way round (`também não`, `ainda não`), so a
match means the insertion point was wrong.

`só` and `apenas` are deliberately absent: `não só ... mas também` and
`não apenas ...` are grammatical correlatives. Exclusives are a scope matter,
handled by the lexicon in `eligibility.check_scope_safety`.
"""


def _negation_target(analysis: Analysis) -> Token | None:
    """Leftmost finite element, moved left over any adjacent proclitic pronoun."""
    finite = [token for token in analysis.finite_chain if token.start_char is not None]
    if not finite:
        return None
    target = min(finite, key=lambda token: token.start_char or 0)

    # Walk left while the immediately preceding token is a proclitic pronoun
    # attached to the finite verb.
    by_index = {token.index: token for token in analysis}
    while True:
        previous = by_index.get(target.index - 1)
        if (
            previous is None
            or previous.upos != "PRON"
            or previous.deprel_base not in PROCLITIC_DEPRELS
            or previous.head != target.index
            or previous.start_char is None
        ):
            return target
        target = previous


def negation_offset(analysis: Analysis) -> int | None:
    """Character offset into `analysis.text` at which to insert the cue."""
    target = _negation_target(analysis)
    if target is None or target.start_char is None:
        return None
    first = analysis.tokens[0] if analysis.tokens else None
    base = first.start_char if first is not None and first.start_char is not None else 0
    offset = target.start_char - base
    if offset < 0 or offset > len(analysis.text):
        return None
    return offset


def has_enclitic_pronoun(analysis: Analysis) -> bool:
    """Whether a clitic pronoun follows its verb (`senta-se`, `dir-se-ia`).

    Negation triggers proclisis, so the well-formed negation of `senta-se` is
    `não se senta` — a clitic relocation, not an insertion. Under the
    insertion-only policy such premises are rejected rather than transformed.
    """
    finite = {token.index for token in analysis.finite_chain}
    by_index = {token.index: token for token in analysis}
    for token in analysis:
        if token.upos != "PRON" or token.deprel_base not in PROCLITIC_DEPRELS:
            continue
        host = by_index.get(token.head)
        if host is None or host.index not in finite:
            continue
        if token.start_char is None or host.start_char is None:
            continue
        if token.start_char > host.start_char:
            return True
    return False


def negate(analysis: Analysis) -> str | None:
    """Return `analysis.text` with `não ` inserted before the finite verb."""
    if has_enclitic_pronoun(analysis):
        return None
    offset = negation_offset(analysis)
    if offset is None:
        return None
    text = analysis.text
    return f"{text[:offset]}{NEGATION_CUE} {text[offset:]}"


def is_pure_insertion(original: str, negated: str) -> bool:
    """Whether `negated` is `original` with exactly one `não ` inserted.

    Exact and tokenisation-independent, unlike a token-count comparison: a count
    is preserved by reordering or substituting existing words, and whitespace
    splitting does not match Portuguese syntactic tokenisation (contractions and
    hyphenated clitics are multiword tokens).
    """
    marker = f"{NEGATION_CUE} "
    if len(negated) != len(original) + len(marker):
        return False
    boundary = 0
    while boundary < len(original) and original[boundary] == negated[boundary]:
        boundary += 1
    return negated == original[:boundary] + marker + original[boundary:]


def placement_is_grammatical(negated_text: str) -> bool:
    """Reject placements the parse allowed but Portuguese word order does not."""
    return UNGRAMMATICAL_PLACEMENT.search(negated_text) is None


def preverbal_span(analysis: Analysis) -> str:
    """Text before the negation point: the subject and any pre-verbal modifiers.

    An orthographic approximation of the background B, used by the hypothesis
    dependence screen. It is not the semantic scope boundary — fronted adjuncts
    and preverbal objects land here but *are* within the cue's scope — so a hit
    is a flag for review, not a verdict.
    """
    offset = negation_offset(analysis)
    return analysis.text[:offset].strip() if offset is not None else ""


def predicate_tokens(analysis: Analysis) -> tuple[Token, ...]:
    """Tokens from the negation target onwards, i.e. what the negation scopes over."""
    target = _negation_target(analysis)
    if target is None:
        return ()
    return analysis.tokens_from(target.index)
