"""Minimal stubs for the `datasets` surface this project uses."""

from collections.abc import Mapping
from typing import Any

def load_dataset(path: str) -> Mapping[str, Any]: ...
def get_dataset_split_names(path: str) -> list[str]: ...
