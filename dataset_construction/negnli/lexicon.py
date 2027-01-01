"""Lexical resources for the scope-purity condition.

Inclusion criterion: **a category appears here only if it names a recognised
semantic class with a literature behind it.** Hand-assembled lists of words that
merely feel negative are not admissible, because their membership cannot be
justified, their coverage is arbitrary, and the condition they implement cannot
be described in a paper except as "words we happened to think of".

The categories kept, and the phenomenon each rests on:

* **N-words and negative concord.** Brazilian Portuguese expresses a single
  semantic negation with preverbal `não` plus a postverbal n-word in some
  configurations and a double negation in others. The interaction is
  construction-dependent, which is the ground for exclusion.
* **Privatives.** `sem` is a downward-entailing, NPI-licensing operator; an
  inserted cue and a privative can take either relative scope.
* **Exclusives.** `só`/`apenas`/`somente` associate with focus, so an inserted
  cue may target the exclusivity rather than the predication.
* **Downward-entailing quantifiers and adverbs.** `pouco`, `raramente`,
  `dificilmente` reverse entailment direction, so the cue does not simply flip
  the predication.
* **Approximatives.** `quase` has its own entailment profile, and negation
  interacts with the approximation rather than the predicate.
* **Neg-raising predicates.** With `achar`, `acreditar`, `parecer`, surface
  negation of the matrix is standardly interpreted in the complement, so the
  cue's target is ambiguous.

Deliberately **not** here:

* *Morphologically negative predicates* (`impossível`, `incapaz`, …). The
  justification would be litotes, which is a gradient pragmatic effect rather
  than a lexical class, and any wordlist implementing it is unprincipled in its
  membership and arbitrary in its coverage.
* *Negative-implicative verbs* (`impedir`, `evitar`, `deixar de`, …). The class
  is real and catalogued for English — Karttunen (1971), and the implication
  signatures of Nairn, Condoravdi & Karttunen (2006) — but no Portuguese
  inventory exists, and a list assembled by intuition has the problem above.
  It is also largely redundant here: these are complement-taking verbs, so the
  uses in which implicativity bites surface as `xcomp`/`ccomp` and are already
  rejected by the single-predication condition. Reinstate only with a source
  inventory, and note that Falk & Martin (2017) find implicativity in French to
  be aspect- and subject-dependent, so a lemma-keyed list would misfire on a
  language with the same perfective/imperfective contrast.
* *Reporting and attitude verbs at large* (`afirmar`, `indicar`, `revelar`, …).
  Negating the matrix of a report is a sound reversal of what the sentence
  asserts; the difficulty is that the hypothesis is usually about the complement,
  which is a hypothesis-dependence question. Most such premises are removed by
  the clausal-complement rule of the single-predication condition anyway.
* *Modals* (`poder`, `dever`). If the premise expresses `◇q`, then `não pode q`
  expresses `¬◇q` — a sound reversal. Modal premises are inadmissible only when
  the hypothesis concerns `q` rather than `◇q`, again a dependence question.

Matching is on lemma + UPOS from the parse already computed. That is coarse:
it does not resolve sense or construction, so the condition over-rejects, and
its rejection rate belongs in the reported figures.
"""

from __future__ import annotations

from collections.abc import Iterable

from .analysis import Analysis, Token

NEGATION_ADVERBS = frozenset({"não", "nunca", "jamais", "tampouco", "nem"})
"""Adverbial n-words. Excluded on negative-concord grounds."""

NEGATIVE_PRONOUNS = frozenset({"ninguém", "nada", "nenhum"})
"""Pronominal and determiner n-words. Same grounds."""

PRIVATIVE_ADPOSITIONS = frozenset({"sem"})
"""Privative `sem`: downward-entailing, and scopally ambiguous with the cue."""

FOCUS_PARTICLES = frozenset({"só", "apenas", "somente", "unicamente"})
"""Exclusives, which associate with focus."""

DOWNWARD_ENTAILING = frozenset({"pouco", "raramente", "dificilmente"})
"""Operators that reverse entailment direction."""

APPROXIMATIVES = frozenset({"quase"})
"""`quase` has its own entailment profile under negation."""

NEG_RAISING_LEMMAS = frozenset({"achar", "acreditar", "parecer"})
"""Predicates whose matrix negation is read in the complement."""

FUNCTION_UPOS = frozenset({"ADP", "AUX", "CCONJ", "SCONJ", "DET", "PRON", "PUNCT"})

LIGHT_VERB_LEMMAS = frozenset({"haver", "existir", "ser", "estar", "ter", "ficar"})
"""Verbs that assert existence or predication without contributing content.

Excluded from the anchoring test, so that `Há um homem` counts as being *about*
the man rather than about `haver`. A heuristic: these lemmas are not uniformly
light, and their status is construction- and sense-dependent.
"""


def _reason(code: str, lemma: str) -> str:
    return f"{code}:{lemma}"


def scope_violations(analysis: Analysis, *, role: str) -> list[str]:
    """Reason codes for every scope-endangering item found in `analysis`.

    `role` is "premise" or "hypothesis" and only labels the reasons, so a
    rejection histogram can distinguish the two.
    """
    violations: list[str] = []

    for token in analysis:
        lemma = token.lemma.lower()
        if token.upos == "ADV" and lemma in NEGATION_ADVERBS:
            violations.append(_reason(f"{role}_negation_adverb", lemma))
        elif token.upos in ("DET", "PRON") and lemma in NEGATIVE_PRONOUNS:
            violations.append(_reason(f"{role}_negative_pronoun", lemma))
        elif token.upos == "ADP" and lemma in PRIVATIVE_ADPOSITIONS:
            violations.append(_reason(f"{role}_privative", lemma))
        elif lemma in FOCUS_PARTICLES:
            violations.append(_reason(f"{role}_focus_particle", lemma))
        elif lemma in DOWNWARD_ENTAILING and token.upos in ("ADV", "DET", "ADJ"):
            violations.append(_reason(f"{role}_downward_entailing", lemma))
        elif lemma in APPROXIMATIVES and token.upos == "ADV":
            violations.append(_reason(f"{role}_approximative", lemma))

    root = analysis.root
    if root is not None and root.lemma.lower() in NEG_RAISING_LEMMAS:
        violations.append(_reason(f"{role}_neg_raising_root", root.lemma.lower()))

    return violations


def content_lemmas(tokens: Iterable[Token]) -> frozenset[str]:
    """Lemmas of tokens that carry lexical content, for the anchoring test."""
    return frozenset(
        token.lemma.lower()
        for token in tokens
        if token.upos not in FUNCTION_UPOS
        and token.lemma.lower() not in LIGHT_VERB_LEMMAS
        and token.lemma.isalpha()
    )
