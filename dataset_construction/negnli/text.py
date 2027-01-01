"""String handling: release-time normalisation and lexical overlap.

Normalisation happens *after* parsing and after negation, never before. v1
normalised first and parsed the result, which meant the parser saw
`um homem , que é grande , está ...` — spaced punctuation it was not trained on,
in exactly the appositive constructions the filter then failed to reject.
"""

from __future__ import annotations

import re
import unicodedata

PUNCTUATION_TO_SPACE = frozenset("!\"#$%&'()*+,./:;<=>?@[\\]^_`{|}~")
"""Hyphen is deliberately absent: `sentando-se` must stay one token."""

SENTENCE_TERMINATOR = " ."

FUNCTION_WORDS = frozenset("""
    a o as os um uma uns umas de da do das dos em no na nos nas e ou que se com
    por para sendo está estão é são ao à aos às seu sua seus suas
    """.split())

MINIMUM_CONTENT_WORD_LENGTH = 3


def normalize_for_release(text: str) -> str:
    """Surround punctuation with spaces and end the string with ` .`.

    This is a serialisation convenience for downstream tokenisers, applied to the
    finished premise variants only.
    """
    characters: list[str] = []
    for position, character in enumerate(text):
        if character in PUNCTUATION_TO_SPACE:
            if characters and characters[-1] != " ":
                characters.append(" ")
            characters.append(character)
            if position + 1 < len(text) and text[position + 1] != " ":
                characters.append(" ")
        else:
            characters.append(character)

    collapsed = re.sub(r"\s+", " ", "".join(characters)).strip()
    if collapsed.endswith(SENTENCE_TERMINATOR):
        return collapsed
    if collapsed.endswith("."):
        collapsed = collapsed[:-1].rstrip()
    return collapsed + SENTENCE_TERMINATOR


def strip_terminator(text: str) -> str:
    """Remove a trailing period, spaced or not."""
    stripped = text.rstrip()
    if stripped.endswith("."):
        stripped = stripped[:-1].rstrip()
    return stripped


def lowercase_initial(text: str) -> str:
    """Lowercase the first character, for a clause in second position."""
    return text[0].lower() + text[1:] if text else text


def fold_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def content_words(text: str) -> frozenset[str]:
    """Lowercase content words, for the lexical overlap guard on fillers."""
    letters_only = re.sub(r"[^\wáéíóúâêôãõàç ]", " ", text.lower())
    return frozenset(
        word
        for word in letters_only.split()
        if word not in FUNCTION_WORDS and len(word) >= MINIMUM_CONTENT_WORD_LENGTH
    )


def jaccard_overlap(left: str, right: str) -> float:
    """Jaccard similarity of the two strings' content-word sets."""
    left_words, right_words = content_words(left), content_words(right)
    if not left_words or not right_words:
        return 0.0
    return len(left_words & right_words) / len(left_words | right_words)


def join_clauses(first: str, second: str, connector: str) -> str:
    """Join two clauses into one premise, lowercasing the second."""
    head = strip_terminator(first)
    tail = lowercase_initial(strip_terminator(second))
    return normalize_for_release(f"{head}{connector}{tail}")
