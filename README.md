# NegNLI Lens

Code to reproduce the results in the paper *"NegNLI-BR: A Brazilian Portuguese Benchmark for Negation in Natural Language Inference"*.

## Setup

Requires [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Usage

### 1. Extraction

Extract hidden states and logits from language models using the [hapaxlegomenon/NegNLI-BR](https://huggingface.co/datasets/hapaxlegomenon/NegNLI-BR) dataset:

```bash
uv run python main.py \
    --cache-dir ./cache \
    --output-dir ./outputs \
    --models allenai/OLMo-2-0425-1B allenai/OLMo-2-0425-1B-SFT \
    --batch-size 4
```

#### Arguments

| Argument | Required | Default | Description |
|---|---|---|---|
| `--cache-dir` | yes | | Directory for HuggingFace cache |
| `--output-dir` | yes | | Directory for safetensors output |
| `--models` | yes | | Model names to process |
| `--dataset` | no | `hapaxlegomenon/NegNLI-BR` | HuggingFace dataset name |
| `--n-samples` | no | all | Number of samples to process |
| `--batch-size` | no | `4` | Batch size |
| `--hf-token` | no | `$HF_TOKEN` | HuggingFace token |
| `--check-tokenizers` | no | | Verify that "pois" (filler word) tokenizes to the same number of tokens as "não" across all models |
| `--two-shot` / `--no-two-shot` | no | `--two-shot` | Use two-shot (default) or zero-shot prompting; output filenames are suffixed with `_two-shot` or `_zero-shot` accordingly |

### 2. Analysis

Compute accuracies, treatment effects, and generate plots from the extraction outputs:

```bash
uv run python analysis.py \
    --input-dir ./outputs \
    --output-dir ./results
```

`analysis.py` accepts the same `--two-shot` / `--no-two-shot` flag (default
`--two-shot`) and must match the prompt mode used during extraction so it
loads the right artifacts.

This produces:
- `results.csv` with per-model accuracy metrics, bootstrap CIs, and ATE statistics
- ATE plots in `results/plots/`
