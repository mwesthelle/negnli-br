#!/bin/bash

# NegNLI Lens Analysis - Example run script
# Modify the paths and parameters as needed for your setup

DATASET_FILE="/path/to/your/neg_nli_dataset_with_interventions_and_fillers_pois.csv"
CACHE_DIR="/path/to/your/cache"
OUTPUT_DIR="/path/to/your/output"

# Example models - modify as needed
MODELS=(
    "Qwen/Qwen2.5-3B"
    "Qwen/Qwen2.5-3B-Instruct"
    "allenai/OLMo-2-0425-1B"
    "TucanoBR/Tucano-2b4"
)

# Convert array to space-separated string
MODELS_STR="${MODELS[*]}"

echo "Starting NegNLI Lens Analysis..."
echo "Dataset: $DATASET_FILE"
echo "Cache: $CACHE_DIR"
echo "Output: $OUTPUT_DIR"
echo "Models: $MODELS_STR"

python main.py \
    --dataset-file "$DATASET_FILE" \
    --cache-dir "$CACHE_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --models $MODELS_STR \
    --n-samples 1000 \
    --batch-size 4 \
    --check-tokenizers

echo "Analysis complete!"
