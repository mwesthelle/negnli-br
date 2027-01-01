"""Hand-built `Analysis` objects, so the pipeline is testable without a parser.

A token is given as `(surface, lemma, upos, deprel, head)`; character offsets are
derived by locating each surface form in the text left to right.
"""

from __future__ import annotations

from collections.abc import Sequence

from negnli.analysis import Analysis, Token

TokenSpec = tuple[str, str, str, str, int]


def make_analysis(
    text: str, tokens: Sequence[TokenSpec], sentence_count: int = 1
) -> Analysis:
    built: list[Token] = []
    cursor = 0
    for index, (surface, lemma, upos, deprel, head) in enumerate(tokens, start=1):
        start = text.index(surface, cursor)
        cursor = start + len(surface)
        built.append(
            Token(
                index=index,
                text=surface,
                lemma=lemma,
                upos=upos,
                deprel=deprel,
                head=head,
                start_char=start,
            )
        )
    return Analysis(text=text, sentence_count=sentence_count, tokens=tuple(built))


# "Um homem está correndo" — the canonical eligible premise.
SIMPLE_PROGRESSIVE = make_analysis(
    "Um homem está correndo",
    [
        ("Um", "um", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 4),
        ("está", "estar", "AUX", "aux", 4),
        ("correndo", "correr", "VERB", "root", 0),
    ],
)

# "O homem é feliz" — copular, root is the predicative adjective.
COPULAR = make_analysis(
    "O homem é feliz",
    [
        ("O", "o", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 4),
        ("é", "ser", "AUX", "cop", 4),
        ("feliz", "feliz", "ADJ", "root", 0),
    ],
)

# "O homem se senta" — proclitic pronoun before the finite verb.
PROCLITIC = make_analysis(
    "O homem se senta",
    [
        ("O", "o", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 4),
        ("se", "se", "PRON", "expl", 4),
        ("senta", "sentar", "VERB", "root", 0),
    ],
)

# "O homem que corre está feliz" — relative clause (acl:relcl).
RELATIVE_CLAUSE = make_analysis(
    "O homem que corre está feliz",
    [
        ("O", "o", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 6),
        ("que", "que", "PRON", "nsubj", 4),
        ("corre", "correr", "VERB", "acl:relcl", 2),
        ("está", "estar", "AUX", "cop", 6),
        ("feliz", "feliz", "ADJ", "root", 0),
    ],
)

# "Um homem está tocando enquanto uma mulher dança" — adverbial clause (advcl).
ADVERBIAL_CLAUSE = make_analysis(
    "Um homem está tocando enquanto uma mulher dança",
    [
        ("Um", "um", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 4),
        ("está", "estar", "AUX", "aux", 4),
        ("tocando", "tocar", "VERB", "root", 0),
        ("enquanto", "enquanto", "SCONJ", "mark", 8),
        ("uma", "um", "DET", "det", 7),
        ("mulher", "mulher", "NOUN", "nsubj", 8),
        ("dança", "dançar", "VERB", "advcl", 4),
    ],
)

# "Um homem corre e salta" — coordinated verb phrase.
VERB_COORDINATION = make_analysis(
    "Um homem corre e salta",
    [
        ("Um", "um", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 3),
        ("corre", "correr", "VERB", "root", 0),
        ("e", "e", "CCONJ", "cc", 5),
        ("salta", "saltar", "VERB", "conj", 3),
    ],
)

# "O homem está cansado e doente" — coordinated *non-verbal* predicates. Under
# UD the adjective heads the copular clause, so the second predication is an ADJ
# conjunct of the root; a rule conditioned on VERB/AUX misses it.
ADJECTIVE_COORDINATION = make_analysis(
    "O homem está cansado e doente",
    [
        ("O", "o", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 4),
        ("está", "estar", "AUX", "cop", 4),
        ("cansado", "cansado", "ADJ", "root", 0),
        ("e", "e", "CCONJ", "cc", 6),
        ("doente", "doente", "ADJ", "conj", 4),
    ],
)

# "Um homem e uma mulher estão correndo" — coordination *below* the root. One
# predication, so this must stay eligible.
SUBJECT_COORDINATION = make_analysis(
    "Um homem e uma mulher estão correndo",
    [
        ("Um", "um", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 7),
        ("e", "e", "CCONJ", "cc", 5),
        ("uma", "um", "DET", "det", 5),
        ("mulher", "mulher", "NOUN", "conj", 2),
        ("estão", "estar", "AUX", "aux", 7),
        ("correndo", "correr", "VERB", "root", 0),
    ],
)

# "O homem senta-se" — enclisis. Negation triggers proclisis, so the well-formed
# result is a clitic relocation rather than an insertion.
ENCLITIC = make_analysis(
    "O homem senta-se",
    [
        ("O", "o", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 3),
        ("senta", "sentar", "VERB", "root", 0),
        ("se", "se", "PRON", "expl", 3),
    ],
)

# "Um homem sem camisa está correndo" — privative `sem` in the subject NP.
PRIVATIVE = make_analysis(
    "Um homem sem camisa está correndo",
    [
        ("Um", "um", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 6),
        ("sem", "sem", "ADP", "case", 4),
        ("camisa", "camisa", "NOUN", "nmod", 2),
        ("está", "estar", "AUX", "aux", 6),
        ("correndo", "correr", "VERB", "root", 0),
    ],
)

# "Um estudo afirma isso" — plain reporting root, no complement clause.
REPORTING_ROOT = make_analysis(
    "Um estudo afirma isso",
    [
        ("Um", "um", "DET", "det", 2),
        ("estudo", "estudo", "NOUN", "nsubj", 3),
        ("afirma", "afirmar", "VERB", "root", 0),
        ("isso", "isso", "PRON", "obj", 3),
    ],
)

# "O homem acha isso" — neg-raising root.
NEG_RAISING_ROOT = make_analysis(
    "O homem acha isso",
    [
        ("O", "o", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 3),
        ("acha", "achar", "VERB", "root", 0),
        ("isso", "isso", "PRON", "obj", 3),
    ],
)

# "Poucos homens estão correndo" — downward-entailing quantifier.
FEW_SUBJECT = make_analysis(
    "Poucos homens estão correndo",
    [
        ("Poucos", "pouco", "DET", "det", 2),
        ("homens", "homem", "NOUN", "nsubj", 4),
        ("estão", "estar", "AUX", "aux", 4),
        ("correndo", "correr", "VERB", "root", 0),
    ],
)

# "Um homem pode correr" — modal auxiliary.
MODAL_AUXILIARY = make_analysis(
    "Um homem pode correr",
    [
        ("Um", "um", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 4),
        ("pode", "poder", "AUX", "aux", 4),
        ("correr", "correr", "VERB", "root", 0),
    ],
)


def hypothesis(text: str, tokens: Sequence[TokenSpec]) -> Analysis:
    return make_analysis(text, tokens)


# "Um homem corre" — anchored to the predicate of SIMPLE_PROGRESSIVE.
ANCHORED_HYPOTHESIS = hypothesis(
    "Um homem corre",
    [
        ("Um", "um", "DET", "det", 2),
        ("homem", "homem", "NOUN", "nsubj", 3),
        ("corre", "correr", "VERB", "root", 0),
    ],
)

# "Há um homem" — existential; supported entirely by the pre-verbal span.
EXISTENTIAL_HYPOTHESIS = hypothesis(
    "Há um homem",
    [
        ("Há", "haver", "VERB", "root", 0),
        ("um", "um", "DET", "det", 3),
        ("homem", "homem", "NOUN", "obj", 1),
    ],
)

# "Uma mulher dorme" — unrelated to the premise predicate.
UNANCHORED_HYPOTHESIS = hypothesis(
    "Uma mulher dorme",
    [
        ("Uma", "um", "DET", "det", 2),
        ("mulher", "mulher", "NOUN", "nsubj", 3),
        ("dorme", "dormir", "VERB", "root", 0),
    ],
)
