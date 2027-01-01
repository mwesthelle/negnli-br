"""Representation extraction module for NegNLI Lens."""

import copy
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import save_file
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
        "topk_ids": topk.indices,
        "topk_logits": topk.values,
        "answer_logits": logits[:, answer_ids.to(logits.device)],
        "logsumexp": torch.logsumexp(logits, dim=-1),
    }


def length_batches(sequences: list[list[int]], batch_size: int) -> list[list[int]]:
    """Group sequence indices into batches of equal length, longest first.

    Equal lengths mean no padding. Longest first surfaces out-of-memory errors at the
    start of a model instead of at the end.
    """
    by_length: dict[int, list[int]] = {}
    for index, sequence in enumerate(sequences):
        by_length.setdefault(len(sequence), []).append(index)
    return [
        by_length[length][start : start + batch_size]
        for length in sorted(by_length, reverse=True)
        for start in range(0, len(by_length[length]), batch_size)
    ]


class RepresentationExtractor:
    """Extracts hidden states and logits from models for NegNLI experiments.

    Two-shot prompts all start with the same examples, so the key/value cache of the
    shared prefix is computed once per model and reused. Only the last position is projected to the
    vocabulary, and the next model downloads while the current one runs.
    """

    def __init__(
        self, config: Config, model_handler: ModelHandler, data_processor: DataProcessor
    ):
        self.config = config
        self.model_handler = model_handler
        self.data_processor = data_processor

    def output_files(self, model_path: str) -> dict[str, tuple[Path, Path]]:
        """Hidden state and logits files of a model, keyed by negation type."""
        name = self.model_handler.get_model_name(model_path)
        out = Path(self.config.output_dir)
        return {
            variant: (
                out / f"last_hidden_states_{variant}_{name}.safetensors",
                out / f"logits_{variant}_{name}.safetensors",
            )
            for variant in self.data_processor.VARIANTS
        }

    def is_done(self, model_path: str) -> bool:
        return all(
            file.exists()
            for files in self.output_files(model_path).values()
            for file in files
        )

    def process_model(self, model_path: str):
        """Run every prompt variant of the dataset through one model."""
        model, tokenizer = self.model_handler.load_model_and_tokenizer(model_path)
        try:
            answer_ids = answer_token_ids(tokenizer)
            self.data_processor.tokenizer = tokenizer
            dataset = self.data_processor.load_dataset(
                self.config.dataset_name,
                self.config.n_samples,
                self.config.dataset_file,
            )
            self._save_sentence_pair_ids(
                dataset, self.model_handler.get_model_name(model_path)
            )
            # All variants in one list: rows of the first variant, then the second...
            sequences = self.data_processor.tokenize_prompts(dataset)
            hidden_states, logits = self._run(model, sequences, answer_ids)
        finally:
            # Drop the last reference first, or the weights stay in GPU memory
            del model
            self.model_handler.free_memory()

        n_rows = len(dataset)
        for i, files in enumerate(self.output_files(model_path).values()):
            rows = slice(i * n_rows, (i + 1) * n_rows)
            tensors = {key: value[rows].clone() for key, value in logits.items()}
            tensors["answer_token_ids"] = answer_ids
            for file, data in zip(
                files, ({"hidden_states": hidden_states[rows].clone()}, tensors)
            ):
                # Rename when complete, so --resume never trusts a partial file
                partial_file = file.with_suffix(".partial")
                save_file(data, str(partial_file))
                partial_file.replace(file)

    def _save_sentence_pair_ids(self, dataset, model_name):
        """Save the dataset row order so outputs can be joined back to the dataset."""
        if "sentence_pair_id" not in dataset.column_names:
            return
        ids = torch.tensor(dataset["sentence_pair_id"], dtype=torch.int64)
        ids_file = (
            Path(self.config.output_dir) / f"sentence_pair_ids_{model_name}.safetensors"
        )
        save_file({"sentence_pair_ids": ids}, str(ids_file))

    @torch.inference_mode()
    def _run(
        self, model, sequences: list[list[int]], answer_ids: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Final hidden state and compact logits at the last token of each sequence."""
        model.eval()
        device = next(model.parameters()).device
        prefix = os.path.commonprefix(sequences)
        # At least one token per sequence must go through the model
        prefix = prefix[: min(map(len, sequences)) - 1]
        prefix_cache = None
        if prefix:
            prefix_cache = model(
                torch.tensor([prefix], device=device), use_cache=True, logits_to_keep=1
            ).past_key_values

        def forward(indices):
            input_ids = torch.tensor(
                [sequences[i][len(prefix) :] for i in indices], device=device
            )
            cache = copy.deepcopy(prefix_cache)
            if cache is not None:
                cache.batch_repeat_interleave(len(indices))
            # The base model returns the final (normalized) state without keeping the
            # states of every layer
            hidden = model.model(
                input_ids=input_ids, past_key_values=cache, use_cache=cache is not None
            ).last_hidden_state[:, -1]
            return hidden, compact_logits(model.lm_head(hidden), answer_ids)

        order, hidden_states, logits = [], [], []
        pending = length_batches(sequences, self.config.batch_size)[::-1]
        with tqdm(total=len(sequences), desc="  Prompts", leave=False) as progress:
            while pending:
                indices = pending.pop()
                try:
                    hidden, compact = forward(indices)
                except torch.OutOfMemoryError:
                    if len(indices) == 1:
                        raise
                    half = len(indices) // 2
                    print(f"  Out of memory: using batches of at most {half}")
                    pending = [
                        batch[start : start + half]
                        for batch in [*pending, indices]
                        for start in range(0, len(batch), half)
                    ]
                    torch.cuda.empty_cache()
                    continue
                order.extend(indices)
                hidden_states.append(hidden)
                logits.append(compact)
                progress.update(len(indices))

        # Back to the original sequence order
        restore = torch.argsort(torch.tensor(order))
        return torch.cat(hidden_states).cpu()[restore], {
            key: torch.cat([batch[key] for batch in logits]).cpu()[restore]
            for key in logits[0]
        }

    def run_analysis(self):
        """Run the complete analysis pipeline."""
        models = self.config.models
        if self.config.resume:
            models = [m for m in models if not self.is_done(m)]
            print(f"Resuming: {len(self.config.models) - len(models)} models are done")
        print(f"Starting analysis with {len(models)} models")
        n = self.config.n_samples
        print(f"Processing {n} samples each" if n else "Processing full dataset")
        print(f"Output directory: {self.config.output_dir}")
        print()

        failed = []
        with ThreadPoolExecutor(max_workers=1) as downloader:
            downloads = {}
            for i, model_path in enumerate(tqdm(models, desc="Models")):
                # Keep one model ahead, so the GPU does not wait for the network
                for path in models[i : i + 2]:
                    if path not in downloads:
                        downloads[path] = downloader.submit(
                            self.model_handler.download, path
                        )
                try:
                    downloads[model_path].result()
                    self.process_model(model_path)
                except Exception as error:
                    # One bad model must not waste the rest of a paid run
                    print(f"  FAILED {model_path}: {type(error).__name__}: {error}")
                    failed.append(model_path)
                self.model_handler.delete_model_cache(model_path)

        if failed:
            raise SystemExit(f"\nFailed models: {' '.join(failed)}")
        print("\nAnalysis complete!")
