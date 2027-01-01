"""Minimal stubs for the Stanza surface this project uses.

Stanza ships no type information. Declaring the handful of attributes
`negnli.analysis` reads keeps the parser boundary type-checked instead of
leaking `Any` into `Token` construction.
"""

from collections.abc import Sequence

__version__: str

class Token:
    start_char: int | None

class Word:
    id: int
    text: str
    lemma: str | None
    upos: str | None
    deprel: str | None
    head: int
    start_char: int | None
    parent: Token | None

class Sentence:
    words: Sequence[Word]

class Document:
    sentences: Sequence[Sentence]

class Pipeline:
    def __init__(
        self,
        lang: str = ...,
        processors: str = ...,
        package: str | None = ...,
        verbose: bool = ...,
    ) -> None: ...
    def __call__(self, text: str) -> Document: ...

def download(lang: str, package: str | None = ..., verbose: bool = ...) -> None: ...
