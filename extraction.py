"""Representation extraction module for NegNLI Lens."""

from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


class RepresentationExtractor:
    """Extracts hidden states and logits from models for NegNLI experiments."""

    def __init__(self, config, model_handler, data_processor):
        self.config = config
        self.model_handler = model_handler
        self.data_processor = data_processor
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.layers_to_analyze: list[int] = []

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

    def _get_total_layers(self, model):
        """Return the number of transformer layers exposed by the model."""
        if hasattr(model.config, "num_hidden_layers"):
            return model.config.num_hidden_layers
        if hasattr(model.config, "n_layer"):
            return model.config.n_layer

        # Fallback: infer from hidden states
        dummy_input = torch.ones(1, 10, dtype=torch.long, device=self.device)
        with torch.no_grad():
            outputs = model(dummy_input, output_hidden_states=True)
        return len(outputs.hidden_states) - 1  # exclude embedding layer

    @staticmethod
    def _select_default_layers(total_layers: int):
        """Select default key layers based on model depth."""
        key_percentages = [0, 0.25, 0.5, 0.75, 1.0]
        key_layers = [int(p * total_layers) for p in key_percentages]
        return sorted({max(0, min(layer, total_layers)) for layer in key_layers})

    def process_model(self, model_path: str, model_pbar=None):
        """Process a single model through the analysis pipeline."""
        if model_pbar:
            model_pbar.set_description(f"Processing: {model_path}")

        # Load model and tokenizer
        model, tokenizer = self.model_handler.load_model_and_tokenizer(model_path)
        model_name = self.model_handler.get_model_name(model_path)

        # Determine layers to analyze for this specific model
        total_layers = self._get_total_layers(model)
        configured_layers = self.config.layers_to_analyze or []
        if configured_layers:
            sanitized_layers = sorted(
                {min(layer, total_layers) for layer in configured_layers if layer >= 0}
            )
            if not sanitized_layers:
                print(
                    f"  Warning: no valid layers from {configured_layers}; falling back to defaults."
                )
                self.layers_to_analyze = self._select_default_layers(total_layers)
            else:
                invalid = [
                    layer
                    for layer in configured_layers
                    if layer < 0 or layer > total_layers
                ]
                if invalid:
                    print(
                        f"  Warning: adjusted out-of-range layers {invalid} to fit 0-{total_layers}"
                    )
                self.layers_to_analyze = sanitized_layers
        else:
            self.layers_to_analyze = self._select_default_layers(total_layers)

        print(
            f"  Analyzing layers: {self.layers_to_analyze} (model depth: {total_layers})"
        )

        # Setup data processor with tokenizer
        self.data_processor.tokenizer = tokenizer

        # Load and process dataset
        dataset = self.data_processor.load_dataset(
            self.config.dataset_file_path, self.config.n_samples
        )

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

        # Create dataloader
        dataloader = DataLoader(
            tokenized_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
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

    def _process_negation_type(self, model, dataloader, negation_type, model_name):
        """Process a specific negation type."""
        # Store states for each layer we're analyzing
        all_layer_states = {layer_idx: [] for layer_idx in self.layers_to_analyze}
        all_last_logits = []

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

                # Extract hidden states from selected layers
                for layer_idx in self.layers_to_analyze:
                    layer_hidden_states = batch_outputs.hidden_states[layer_idx]
                    last_token_states = layer_hidden_states[batch_indices, last_indices]
                    all_layer_states[layer_idx].append(last_token_states)

                # Extract logits
                logits_at_last_position = batch_outputs.logits[
                    batch_indices, last_indices
                ]
                all_last_logits.append(logits_at_last_position)

                # Clear memory
                del batch_outputs
                torch.cuda.empty_cache()

        # Save results for each layer
        output_path = Path(self.config.output_dir)

        for layer_idx in self.layers_to_analyze:
            layer_states = torch.cat(all_layer_states[layer_idx], dim=0).cpu()
            if layer_idx == self.layers_to_analyze[-1]:
                hidden_states_file = (
                    output_path
                    / f"last_hidden_states_{negation_type}_{model_name}.safetensors"
                )
            else:
                hidden_states_file = (
                    output_path
                    / f"layer_{layer_idx}_hidden_states_{negation_type}_{model_name}.safetensors"
                )
            save_file({"hidden_states": layer_states}, str(hidden_states_file))

        # Save logits
        all_last_logits = torch.cat(all_last_logits, dim=0).cpu()
        logits_file = output_path / f"logits_{negation_type}_{model_name}.safetensors"
        save_file({"logits": all_last_logits}, str(logits_file))

        torch.cuda.empty_cache()

    def run_analysis(self):
        """Run the complete analysis pipeline."""
        print(f"Starting analysis with {len(self.config.models)} models")
        print(f"Processing {self.config.n_samples} samples each")
        print(f"Output directory: {self.config.output_dir}")
        print()

        model_pbar = tqdm(self.config.models, desc="Models", position=0)
        for model_path in model_pbar:
            self.process_model(model_path, model_pbar=model_pbar)
        model_pbar.close()

        print("\nAnalysis complete!")
