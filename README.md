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
    --batch-size 128
```

#### Arguments

| Argument | Required | Default | Description |
|---|---|---|---|
| `--cache-dir` | yes | | Directory for HuggingFace cache |
| `--output-dir` | yes | | Directory for safetensors output |
| `--models` | yes | | Model names to process |
| `--dataset` | no | `hapaxlegomenon/NegNLI-BR` | HuggingFace dataset name |
| `--n-samples` | no | all | Number of samples to process |
| `--dataset-file` | no | | Local CSV to use instead of `--dataset` |
| `--batch-size` | no | `128` | Largest batch size; halved automatically when memory runs out |
| `--resume` | no | | Skip models whose output files already exist |
| `--zero-shot` | no | | Leave the two solved examples out of the prompt; outputs go to `<output-dir>/zero-shot` |
| `--hf-token` | no | `$HF_TOKEN` | HuggingFace token |
| `--check-tokenizers` | no | | Verify that "pois" (filler word) tokenizes to the same number of tokens as "não" across all models |

### 2. Analysis

Compute accuracies, treatment effects, and generate plots from the extraction outputs:

```bash
uv run python analysis.py \
    --input-dir ./outputs \
    --output-dir ./results
```

This produces:
- `results.csv` with per-model accuracy metrics, bootstrap CIs, and ATE statistics
- ATE plots in `results/plots/`

### 3. Two-shot vs zero-shot

Run the extraction a second time with `--zero-shot` and the same dataset, then compare both prompts:

```bash
uv run python compare_prompts.py \
    --two-shot-dir ./outputs \
    --zero-shot-dir ./outputs/zero-shot \
    --dataset-file ./negnli_br.csv \
    --output-dir ./results
```

The CSV needs `sentence_pair_id` and `base_id` columns. This produces:
- `prompt_ablation_models.csv` with each model's accuracy under both prompts and the difference
- `prompt_ablation_pairs.csv` with how much more (or less) the examples help each post-trained model than its base model

Both report top-1 accuracy and a forced choice between "Sim" and "Não", since a model without examples may answer in another format. To get treatment effects for the zero-shot prompt, run `analysis.py` with `--input-dir ./outputs/zero-shot`.
