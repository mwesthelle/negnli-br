"""Parsing, and a serialisable view of what the pipeline needs from a parse.

The rest of the package never touches a Stanza object. It works with `Analysis`,
a small immutable record of exactly the token-level features the eligibility,
negation and screening stages consult. Two consequences:

* the expensive parse can be cached to disk as JSON, and
* every downstream stage can be unit-tested against hand-built `Analysis`
  objects, with no parser and no model download.

The text handed to the parser is the *raw* source text, not the
space-around-punctuation form used for release. Normalising first would show the
parser input it was never trained on, which is exactly where the v1 filter failed
(appositives and comma-delimited adjuncts). See `text.normalize_for_release`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from attrs import asdict, define

if TYPE_CHECKING:
    import stanza

AUXILIARY_DEPRELS = frozenset({"aux", "cop"})
SUBJECT_DEPRELS = frozenset({"nsubj", "csubj"})


@define(frozen=True)
class Token:
    """One syntactic word, with the fields the pipeline actually uses."""

    index: int
    text: str
    lemma: str
    upos: str
    deprel: str
    head: int
    start_char: int | None

    @property
    def deprel_base(self) -> str:
        """`acl:relcl` -> `acl`, `nsubj:pass` -> `nsubj`."""
        return self.deprel.split(":")[0]

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> Token:
        start_char = payload["start_char"]
        return cls(
            index=int(cast(int, payload["index"])),
            text=str(payload["text"]),
            lemma=str(payload["lemma"]),
            upos=str(payload["upos"]),
            deprel=str(payload["deprel"]),
            head=int(cast(int, payload["head"])),
            start_char=None if start_char is None else int(cast(int, start_char)),
        )


@define(frozen=True)
class Analysis:
    """Parse of a single input string."""

    text: str
    sentence_count: int
    tokens: tuple[Token, ...]

    # -- structure ----------------------------------------------------------
    @property
    def root(self) -> Token | None:
        return next((token for token in self.tokens if token.deprel == "root"), None)

    def dependents_of(self, head: Token) -> tuple[Token, ...]:
        return tuple(token for token in self.tokens if token.head == head.index)

    @property
    def finite_chain(self) -> tuple[Token, ...]:
        """The root plus its auxiliary and copular dependents.

        For a single-predication clause this is the full set of finite verbal
        material, and its leftmost member is where negation attaches.
        """
        root = self.root
        if root is None:
            return ()
        auxiliaries = [
            token
            for token in self.dependents_of(root)
            if token.deprel_base in AUXILIARY_DEPRELS
        ]
        return (root, *auxiliaries)

    @property
    def has_copula(self) -> bool:
        root = self.root
        if root is None:
            return False
        return any(token.deprel == "cop" for token in self.dependents_of(root))

    @property
    def has_overt_subject(self) -> bool:
        return any(token.deprel_base in SUBJECT_DEPRELS for token in self.tokens)

    # -- lexical views ------------------------------------------------------
    @property
    def lemmas(self) -> frozenset[str]:
        return frozenset(token.lemma.lower() for token in self.tokens)

    def lemmas_with_upos(self, *upos: str) -> frozenset[str]:
        wanted = frozenset(upos)
        return frozenset(
            token.lemma.lower() for token in self.tokens if token.upos in wanted
        )

    def tokens_from(self, start_index: int) -> tuple[Token, ...]:
        return tuple(token for token in self.tokens if token.index >= start_index)

    def tokens_before(self, start_index: int) -> tuple[Token, ...]:
        return tuple(token for token in self.tokens if token.index < start_index)

    def __iter__(self) -> Iterator[Token]:
        return iter(self.tokens)

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> Analysis:
        tokens = cast(Sequence[Mapping[str, object]], payload["tokens"])
        return cls(
            text=str(payload["text"]),
            sentence_count=int(cast(int, payload["sentence_count"])),
            tokens=tuple(Token.from_json(item) for item in tokens),
        )


class Analyzer(Protocol):
    """Anything that turns a string into an `Analysis`."""

    def __call__(self, text: str) -> Analysis | None: ...


class StanzaAnalyzer:
    """Stanza-backed analyzer with an on-disk JSON cache.

    The cache is keyed by the SHA-1 of the input text *and* a fingerprint of the
    pipeline configuration, so changing the parser package invalidates it rather
    than silently reusing parses from a different model.
    """

    def __init__(
        self,
        language: str = "pt",
        processors: str = "tokenize,mwt,pos,lemma,depparse",
        package: str | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self.language = language
        self.processors = processors
        self.package = package
        self.cache_path = cache_path
        self._pipeline: stanza.Pipeline | None = None
        self._cache: dict[str, dict[str, object]] = {}
        if cache_path is not None and cache_path.exists():
            self._cache = cast(
                "dict[str, dict[str, object]]",
                json.loads(cache_path.read_text(encoding="utf-8")),
            )

    @property
    def fingerprint(self) -> str:
        parts = [self.language, self.processors, self.package or "default"]
        try:  # record the parser version when it is importable
            import stanza

            parts.append(stanza.__version__)
        except ImportError:
            parts.append("stanza-not-installed")
        return "|".join(parts)

    def _cache_key(self, text: str) -> str:
        digest = hashlib.sha1(f"{self.fingerprint}\x00{text}".encode("utf-8"))
        return digest.hexdigest()

    def _ensure_pipeline(self) -> stanza.Pipeline:
        if self._pipeline is None:
            import stanza

            stanza.download(self.language, package=self.package, verbose=False)
            self._pipeline = stanza.Pipeline(
                lang=self.language,
                processors=self.processors,
                package=self.package,
                verbose=False,
            )
        return self._pipeline

    def __call__(self, text: str) -> Analysis | None:
        key = self._cache_key(text)
        cached = self._cache.get(key)
        if cached is not None:
            return Analysis.from_json(cached) if cached else None

        analysis = self._parse(text)
        self._cache[key] = asdict(analysis) if analysis is not None else {}
        return analysis

    def _parse(self, text: str) -> Analysis | None:
        document = self._ensure_pipeline()(text)
        if not document.sentences:
            return None
        sentence = document.sentences[0]
        tokens = tuple(
            Token(
                index=word.id,
                text=word.text,
                lemma=(word.lemma or word.text),
                upos=(word.upos or "X"),
                deprel=(word.deprel or "dep"),
                head=word.head,
                start_char=_start_char(word),
            )
            for word in sentence.words
        )
        return Analysis(
            text=text, sentence_count=len(document.sentences), tokens=tokens
        )

    def analyse_many(self, texts: Iterable[str]) -> list[Analysis | None]:
        return [self(text) for text in texts]

    def save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, ensure_ascii=False), encoding="utf-8"
        )


def _start_char(word: stanza.Word) -> int | None:
    """Character offset of a Stanza word, falling back to its surface token.

    Multi-word tokens (`do` -> `de` + `o`) carry no offset of their own, so the
    enclosing token's offset is used.
    """
    if word.start_char is not None:
        return word.start_char
    return word.parent.start_char if word.parent is not None else None
