from functools import partial
from string import Template
from textwrap import dedent
from typing import Any

import torch
from datasets import load_dataset, Dataset
from torch.nn.utils.rnn import pad_sequence


PROMPT_TEMPLATE = Template(
    dedent("""
    Premissa: Sócrates é homem e todo homem é mortal .
    Hipótese: Sócrates é mortal .
    A premissa implica a hipótese (Sim/Não)? Sim

    Premissa: Pedro tem dois irmãos.
    Hipótese: Pedro é alto.
    A premissa implica a hipótese (Sim/Não)? Não

    Premissa: $premise
    Hipótese: $hypothesis
    A premissa implica a hipótese (Sim/Não)? 
""").strip("\n")
)


class DataProcessor:
    """Handles data loading, processing, and tokenization."""

    VARIANTS = [
        "no_negation",
        "important_filler",
        "non_important_filler",
        "important_negation",
        "non_important_negation",
    ]

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def load_dataset(
        self,
        dataset_name: str,
        n_samples: int | None = None,
        dataset_file: str | None = None,
    ) -> Dataset:
        """Load and prepare the dataset from HuggingFace or a local CSV file."""
        if dataset_file:
            dataset = load_dataset("csv", data_files=dataset_file)["train"]
        else:
            dataset = load_dataset(dataset_name)["train"]
        dataset = dataset.rename_column(
            "premise_with_unimportant_negation",
            "premise_with_non_important_negation",
        )

        def derive_filler_columns(example):
            example["premise_with_important_filler"] = example[
                "premise_with_important_negation"
            ].replace("não", "pois")
            example["premise_with_non_important_filler"] = example[
                "premise_with_non_important_negation"
            ].replace("não", "pois")
            return example

        dataset = dataset.map(derive_filler_columns)
        columns = [
            "premise_without_negation",
            "premise_with_important_filler",
            "premise_with_non_important_filler",
            "premise_with_important_negation",
            "premise_with_non_important_negation",
            "hypothesis",
        ]
        # Keep row identifiers so outputs can be joined back to the dataset
        if "sentence_pair_id" in dataset.column_names:
            columns.append("sentence_pair_id")
        dataset = dataset.select_columns(columns)
        dataset = dataset.shuffle(seed=42)
        if n_samples is not None:
            dataset = dataset.select(range(n_samples))
        return dataset

    def build_row(self, row: dict[str, Any]) -> dict[str, tuple]:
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

        result = {}
        for premise_key, result_key in zip(premise_keys, self.VARIANTS):
            prompt = partial_substitute(premise=row[premise_key])
            result[result_key] = tuple(prompt.split(" "))

        return result

    def tokenize_function(self, example: dict[str, tuple]) -> dict[str, torch.Tensor]:
        """Tokenize all variants of the example."""
        result = {}
        for variant in self.VARIANTS:
            tokenized = self.tokenizer(
                example[variant], is_split_into_words=True, return_tensors="pt"
            )
            result[f"input_ids_{variant}"] = tokenized["input_ids"].squeeze(0)
            result[f"attention_mask_{variant}"] = tokenized["attention_mask"].squeeze(0)

        return result

    def collate_fn(self, batch):
        """Collate function for DataLoader."""
        # Initialize lists for each variant
        collected = {}
        for variant in self.VARIANTS:
            collected[f"input_ids_{variant}"] = []
            collected[f"attention_mask_{variant}"] = []

        # Collect all tensors
        for example in batch:
            for variant in self.VARIANTS:
                collected[f"input_ids_{variant}"].append(
                    example[f"input_ids_{variant}"]
                )
                collected[f"attention_mask_{variant}"].append(
                    example[f"attention_mask_{variant}"]
                )

        # Pad sequences
        result = {}
        for variant in self.VARIANTS:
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
