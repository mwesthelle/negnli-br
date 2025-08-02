# NegNLI Lens Analysis

This project analyzes language models' understanding of negation using the NegNLI dataset with controlled interventions.

## Usage

Run the analysis with the following command:

```bash
python main.py \
    --dataset-file /path/to/your/dataset.csv \
    --cache-dir /path/to/cache \
    --output-dir /path/to/output \
    --models "Qwen/Qwen2.5-3B" "Qwen/Qwen2.5-7B" \
    --n-samples 1000 \
    --batch-size 4
```

### Required Arguments

- `--dataset-file`: Path to the CSV dataset file
- `--cache-dir`: Directory for HuggingFace cache files
- `--output-dir`: Directory where results will be saved
- `--models`: List of model names to process

### Optional Arguments

- `--hf-token`: HuggingFace token (can also be set via HF_TOKEN environment variable)
- `--n-samples`: Number of samples to process (default: 1000)
- `--batch-size`: Batch size for processing (default: 4)
- `--check-tokenizers`: Check tokenizer compatibility before processing

## Example

```bash
python main.py \
    --dataset-file ./neg_nli_dataset_with_interventions_and_fillers_pois.csv \
    --cache-dir ./cache \
    --output-dir ./results \
    --models "Qwen/Qwen2.5-3B" "allenai/OLMo-2-0425-1B" "TucanoBR/Tucano-2b4" \
    --n-samples 500 \
    --batch-size 2 \
    --check-tokenizers
```

## Output

The script will generate `.safetensors` files in the output directory containing:
- Last hidden states for each negation type and model
- Logits for each negation type and model

Files are named following the pattern:
- `last_hidden_states_{negation_type}_{model_name}.safetensors`
- `logits_{negation_type}_{model_name}.safetensors`

Where `negation_type` is one of:
- `important_filler`
- `non_important_filler`  
- `important_negation`
- `non_important_negation`

## Dataset Format

The dataset should be a CSV file with the following columns:
- `premise_without_negation`
- `premise_with_important_filler`
- `premise_with_non_important_filler`
- `premise_with_important_negation`
- `premise_with_non_important_negation`
- `hypothesis`
