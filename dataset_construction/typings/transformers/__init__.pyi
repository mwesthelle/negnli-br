"""Minimal stubs for the `transformers` surface this project uses.

Only the text-classification pipeline, and only the shape `NliScreen` reads back:
a list of `{"label": ..., "score": ...}` records, possibly nested one level when
`top_k=None`.
"""

from typing import Any, TypedDict

class ClassificationScore(TypedDict):
    label: str
    score: float

class PipelineInput(TypedDict):
    text: str
    text_pair: str

class TextClassificationPipeline:
    def __call__(
        self, inputs: PipelineInput, **kwargs: Any
    ) -> list[ClassificationScore] | list[list[ClassificationScore]]: ...

def pipeline(
    task: str,
    model: str = ...,
    device: int | None = ...,
    top_k: int | None = ...,
    **kwargs: Any,
) -> TextClassificationPipeline: ...
