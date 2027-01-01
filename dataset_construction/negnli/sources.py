"""Loading and harmonising the source corpora.

Isolated in its own module, and deliberately **not** re-exported from
`negnli/__init__.py`, because it is the only part of the package that needs
`datasets` installed. Everything else — eligibility, negation, screening,
pairing, assembly — runs on plain strings and parses, and the test suite
exercises all of it with no corpus and no network.

Keeping the dependency inside a function would achieve the same thing until an
import sorter hoists it to module scope, at which point importing the package
starts requiring the corpus library. A separate module is robust to that.
"""

from __future__ import annotations

import pandas as pd
from datasets import get_dataset_split_names, load_dataset

SCHEMA = ["premise", "hypothesis", "entailment_judgment"]

SOURCE_LABEL_ENTAILMENT = 1

ASSIN2_REPOSITORY = "nilc-nlp/assin2"
INFERBR_REPOSITORY = "hapaxlegomenon/InferBR"

INFERBR_TO_BINARY = {0: 0, 1: 1, 2: 0}
"""InferBR is three-way: 0 contradiction, 1 entailment, 2 neutral."""


def _flatten(repository: str) -> pd.DataFrame:
    """All splits of a Hub dataset concatenated into one frame."""
    dataset = load_dataset(repository)
    splits = get_dataset_split_names(repository)
    frames = [pd.DataFrame(dataset[split]) for split in splits]
    return pd.concat(frames, ignore_index=True)


def load_source_instances() -> pd.DataFrame:
    """ASSIN 2 and InferBR, reduced to entailment instances in a common schema."""
    assin: pd.DataFrame = _flatten(ASSIN2_REPOSITORY)[SCHEMA].copy()
    assin["source"] = "assin2"

    inferbr: pd.DataFrame = _flatten(INFERBR_REPOSITORY).rename(
        columns={"label": "entailment_judgment"}
    )
    judgments: pd.Series = inferbr["entailment_judgment"]
    inferbr["entailment_judgment"] = judgments.map(INFERBR_TO_BINARY)
    inferbr = inferbr[SCHEMA].copy()
    inferbr["source"] = "inferbr"

    combined = pd.concat([assin, inferbr], ignore_index=True)
    entailing: pd.DataFrame = combined.loc[
        combined["entailment_judgment"] == SOURCE_LABEL_ENTAILMENT
    ]
    deduplicated = entailing.drop_duplicates(subset=["premise", "hypothesis"])
    return deduplicated.reset_index(drop=True)
