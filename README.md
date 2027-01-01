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
| `--dataset-file` | no | | Local CSV to use instead of `--dataset` |
| `--n-samples` | no | all | Number of samples to process |
| `--batch-size` | no | `4` | Batch size |
| `--hf-token` | no | `$HF_TOKEN` | HuggingFace token |
| `--check-tokenizers` | no | | Verify that "pois" (filler word) tokenizes to the same number of tokens as "não" across all models |

### 2. Analysis

Compute accuracies, treatment effects, and generate plots from the extraction outputs:

```bash
uv run python analysis.py \
    --input-dir ./outputs \
    --output-dir ./results \
    --models allenai/OLMo-2-0425-1B allenai/OLMo-2-0425-1B-SFT
```

Pass the same models you extracted. Without `--models`, the analysis expects outputs for all 26 models in the paper. If any requested model is missing files, it lists them and stops before computing anything.

#### Arguments

| Argument | Required | Default | Description |
|---|---|---|---|
| `--input-dir` | yes | | Directory with the extraction outputs |
| `--output-dir` | no | `output` | Directory for the results CSV and plots |
| `--models` | no | all 26 | Models to analyze, from the lists in `analysis.py` |
| `--dataset-file` | no | | CSV used for extraction, with `sentence_pair_id` and `base_id` columns |

With `--dataset-file`, confidence intervals resample whole base items, because rows built from the same item are not independent. Without it, they resample single rows. The Hugging Face copy has no `base_id` column, so grouped intervals need a local CSV that does. To get grouped intervals, pass the same CSV as `--dataset-file` to both `main.py` and `analysis.py`. The `bootstrap_unit` column of `results.csv` records which was used.

This produces:
- `results.csv` with per-model accuracy metrics, bootstrap CIs, and ATE statistics
- Treatment effect plots in `results/plots/`
