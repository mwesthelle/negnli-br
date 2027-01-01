"""Representation extraction module for NegNLI Lens."""

from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import Config
from data_processing import DataProcessor
from model_utils import ModelHandler

# Number of highest-scoring vocabulary entries kept per row in the compact logits
TOP_K = 20
# Answer words whose logits are always kept, whatever their rank. The leading space
# matches the prompt, where the answer follows "? "
ANSWER_WORDS = (" Sim", " Não")


def answer_token_ids(tokenizer) -> torch.Tensor:
    """Token ids for ANSWER_WORDS, encoded the same way analysis scripts do."""
    ids = []
    for word in ANSWER_WORDS:
        encoded = tokenizer.encode(word, add_special_tokens=False)
        if len(encoded) != 1:
            print(f"  Warning: {word!r} encodes to {encoded}; keeping first token only")
        ids.append(encoded[0])
    return torch.tensor(ids, dtype=torch.int64)


def compact_logits(
    logits: torch.Tensor, answer_ids: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Reduce full-vocabulary logits to what the analysis needs.

    Keeps the top-k token ids and logits (the argmax is topk_ids[:, 0]), the logits
    of the answer tokens, and the logsumexp over the vocabulary so any kept logit can
    be turned into a log-probability.
    """
    logits = logits.float()
    topk = torch.topk(logits, TOP_K, dim=-1)
    return {
        "topk_ids": topk.indices.cpu(),
        "topk_logits": topk.values.cpu(),
        "answer_logits": logits[:, answer_ids.to(logits.device)].cpu(),
        "logsumexp": torch.logsumexp(logits, dim=-1).cpu(),
    }


class RepresentationExtractor:
    """Extracts hidden states and logits from models for NegNLI experiments."""

    def __init__(
        self, config: Config, model_handler: ModelHandler, data_processor: DataProcessor
    ):
        self.config = config
        self.model_handler = model_handler
        self.data_processor = data_processor
        self.device: torch.device | None = None

        # Define which negation types to process
        self.negation_type_to_tensors = {
            "no_negation": {
                "input_ids": "input_ids_no_negation",
                "attention_mask": "attention_mask_no_negation",
            },
            "important_filler": {
                "input_ids": "input_ids_important_filler",
                "attention_mask": "attention_mask_important_filler",
            },
            "non_important_filler": {
                "input_ids": "input_ids_non_important_filler",
                "attention_mask": "attention_mask_non_important_filler",
            },
            "important_negation": {
                "input_ids": "input_ids_important_negation",
                "attention_mask": "attention_mask_important_negation",
            },
            "non_important_negation": {
                "input_ids": "input_ids_non_important_negation",
                "attention_mask": "attention_mask_non_important_negation",
            },
        }

    def process_model(self, model_path: str, model_pbar=None):
        """Process a single model through the analysis pipeline."""
        if model_pbar:
            model_pbar.set_description(f"Processing: {model_path}")

        # Load model and tokenizer
        model, tokenizer = self.model_handler.load_model_and_tokenizer(model_path)
        model_name = self.model_handler.get_model_name(model_path)
        self.device = next(model.parameters()).device
        self.answer_ids = answer_token_ids(tokenizer)

        # Setup data processor with tokenizer
        self.data_processor.tokenizer = tokenizer

        # Load and process dataset
        dataset = self.data_processor.load_dataset(
            self.config.dataset_name, self.config.n_samples, self.config.dataset_file
        )
        self._save_sentence_pair_ids(dataset, model_name)

        # Process dataset through build_row and tokenization
        processed_dataset = dataset.map(self.data_processor.build_row)
        processed_dataset = processed_dataset.remove_columns(
            [
                "premise_without_negation",
                "premise_with_important_filler",
                "premise_with_non_important_filler",
                "premise_with_important_negation",
                "premise_with_non_important_negation",
            ]
        )

        tokenized_dataset = processed_dataset.map(self.data_processor.tokenize_function)
        tokenized_dataset.set_format(type="torch")

        # Create dataloader. No shuffling: every negation type must iterate rows in
        # the same order so that row i refers to the same example in every output.
        dataloader = DataLoader(
            tokenized_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=self.data_processor.collate_fn,
        )

        # Process each negation type
        negation_pbar = tqdm(
            self.negation_type_to_tensors.keys(),
            desc="Negation types",
            leave=False,
            position=1,
        )
        for negation_type in negation_pbar:
            negation_pbar.set_description(f"  {negation_type}")
            self._process_negation_type(model, dataloader, negation_type, model_name)
        negation_pbar.close()

        # Cleanup
        self.model_handler.cleanup_model(model)

        # Delete cached model files from disk
        if model_pbar:
            model_pbar.set_description(f"Cleaning up: {model_path}")
        self.model_handler.delete_model_cache(model_path)

    def _save_sentence_pair_ids(self, dataset, model_name):
        """Save the dataset row order so outputs can be joined back to the dataset."""
        if "sentence_pair_id" not in dataset.column_names:
            return
        ids = torch.tensor(dataset["sentence_pair_id"], dtype=torch.int64)
        ids_file = (
            Path(self.config.output_dir) / f"sentence_pair_ids_{model_name}.safetensors"
        )
        save_file({"sentence_pair_ids": ids}, str(ids_file))

    def _process_negation_type(self, model, dataloader, negation_type, model_name):
        """Process a specific negation type."""
        all_last_hidden_states = []
        all_compact_logits = []

        tensor_keys = self.negation_type_to_tensors[negation_type]

        for batch in tqdm(dataloader, desc="    Batches", leave=False, position=2):
            with torch.inference_mode():
                input_ids = batch[tensor_keys["input_ids"]].to(self.device)
                attention_mask = batch[tensor_keys["attention_mask"]].to(self.device)

                # Forward pass
                batch_outputs = model(
                    input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    output_logits=True,
                )

                # Get indices of last tokens before padding
                seq_lengths = attention_mask.sum(dim=1)
                last_indices = seq_lengths - 1
                batch_indices = torch.arange(input_ids.size(0), device=self.device)

                # Extract last-layer hidden states and compact logits
                last_hidden_states = batch_outputs.hidden_states[-1]
                all_last_hidden_states.append(
                    last_hidden_states[batch_indices, last_indices].cpu()
                )
                all_compact_logits.append(
                    compact_logits(
                        batch_outputs.logits[batch_indices, last_indices],
                        self.answer_ids,
                    )
                )

                # Clear memory
                del batch_outputs, last_hidden_states
                torch.cuda.empty_cache()

        # Save results
        output_path = Path(self.config.output_dir)

        all_last_hidden_states = torch.cat(all_last_hidden_states, dim=0).cpu()
        hidden_states_file = (
            output_path / f"last_hidden_states_{negation_type}_{model_name}.safetensors"
        )
        save_file({"hidden_states": all_last_hidden_states}, str(hidden_states_file))

        logits_tensors = {
            key: torch.cat([batch[key] for batch in all_compact_logits], dim=0)
            for key in all_compact_logits[0]
        }
        logits_tensors["answer_token_ids"] = self.answer_ids
        logits_file = output_path / f"logits_{negation_type}_{model_name}.safetensors"
        save_file(logits_tensors, str(logits_file))

        torch.cuda.empty_cache()

    def run_analysis(self):
        """Run the complete analysis pipeline."""
        print(f"Starting analysis with {len(self.config.models)} models")
        n = self.config.n_samples
        print(f"Processing {n} samples each" if n else "Processing full dataset")
        print(f"Output directory: {self.config.output_dir}")
        print()

        model_pbar = tqdm(self.config.models, desc="Models", position=0)
        for model_path in model_pbar:
            self.process_model(model_path, model_pbar=model_pbar)
        model_pbar.close()

        print("\nAnalysis complete!")
