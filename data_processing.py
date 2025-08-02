"""Data processing module for NegNLI Lens analysis."""

from functools import partial
from string import Template
from textwrap import dedent
from typing import Dict, Any

import torch
from datasets import load_dataset, Dataset
from torch.nn.utils.rnn import pad_sequence


PROMPT_TEMPLATE = Template(
    dedent("""
    Premissa: Sócrates é homem e todo homem é mortal .
    Hipótese: Sócrates é mortal .
    A. Implicação
    B. Outro

    Resposta: A

    Premissa: $premise
    Hipótese: $hypothesis
    A. Implicação
    B. Outro

    Resposta:
""").strip("\n")
)


class DataProcessor:
    """Handles data loading, processing, and tokenization."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def load_dataset(self, file_path: str, n_samples: int) -> Dataset:
        """Load and prepare the dataset."""
        dataset = load_dataset("csv", data_files=file_path)["train"]
        columns = [
            "premise_without_negation",
            "premise_with_important_filler",
            "premise_with_non_important_filler",
            "premise_with_important_negation",
            "premise_with_non_important_negation",
            "hypothesis",
        ]
        dataset = dataset.select_columns(columns)
        dataset.set_format(type="torch", columns=columns)
        return dataset.shuffle(seed=42).select(range(n_samples))

    def build_row(self, row: Dict[str, Any]) -> Dict[str, tuple]:
        """Build prompt tuples for each column."""
        hypothesis = row["hypothesis"]
        partial_substitute = partial(PROMPT_TEMPLATE.substitute, hypothesis=hypothesis)

        # Build prompts and split into word tuples
        premise_keys = [
            "premise_without_negation",
            "premise_with_important_filler",
            "premise_with_non_important_filler",
            "premise_with_important_negation",
            "premise_with_non_important_negation",
        ]

        result_keys = [
            "no_negation",
            "important_filler",
            "non_important_filler",
            "important_negation",
            "non_important_negation",
        ]

        result = {}
        for premise_key, result_key in zip(premise_keys, result_keys):
            prompt = partial_substitute(premise=row[premise_key])
            result[result_key] = tuple(prompt.split(" "))

        return result

    def tokenize_function(self, example: Dict[str, tuple]) -> Dict[str, torch.Tensor]:
        """Tokenize all variants of the example."""
        variants = [
            "no_negation",
            "important_filler",
            "non_important_filler",
            "important_negation",
            "non_important_negation",
        ]

        result = {}
        for variant in variants:
            tokenized = self.tokenizer(
                example[variant], is_split_into_words=True, return_tensors="pt"
            )
            result[f"input_ids_{variant}"] = tokenized["input_ids"].squeeze(0)
            result[f"attention_mask_{variant}"] = tokenized["attention_mask"].squeeze(0)

        return result

    def collate_fn(self, batch):
        """Collate function for DataLoader."""
        # Initialize lists for each variant
        variants = [
            "no_negation",
            "important_filler",
            "non_important_filler",
            "important_negation",
            "non_important_negation",
        ]

        collected = {}
        for variant in variants:
            collected[f"input_ids_{variant}"] = []
            collected[f"attention_mask_{variant}"] = []

        # Collect all tensors
        for example in batch:
            for variant in variants:
                collected[f"input_ids_{variant}"].append(
                    example[f"input_ids_{variant}"]
                )
                collected[f"attention_mask_{variant}"].append(
                    example[f"attention_mask_{variant}"]
                )

        # Pad sequences
        result = {}
        for variant in variants:
            result[f"input_ids_{variant}"] = pad_sequence(
                collected[f"input_ids_{variant}"],
                batch_first=True,
                padding_value=self.tokenizer.pad_token_id,
            )
            result[f"attention_mask_{variant}"] = pad_sequence(
                collected[f"attention_mask_{variant}"],
                batch_first=True,
                padding_value=0,
            )

        return result


def check_tokenizer_compatibility(models):
    """Check filler word tokenization compatibility across models."""
    from transformers import AutoTokenizer

    print("Checking tokenizer compatibility...")

    for model in models:
        if model.startswith("allenai"):
            tokenizer = AutoTokenizer.from_pretrained(model, add_prefix_space=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model)

        tok_encode = partial(tokenizer.encode, add_special_tokens=False)
        words = ["ah", "bla", "né", "tipo", "pois", "então", "coisa"]
        encoded_nao = tok_encode("não")
        encoded_words = [tok_encode(word) for word in words]

        print(f"\nModel: {model}")
        for word, encoded_word in zip(words, encoded_words):
            if len(encoded_nao) == len(encoded_word):
                print(f"  {word}: {encoded_word}")

        print("-" * 80)
        # Verify that "pois" works for this model family
        assert len(encoded_nao) == len(tok_encode("pois")), (
            f"Revise filler word candidate for {model}"
        )

    print("✓ All tokenizers compatible with 'pois' as filler word")
