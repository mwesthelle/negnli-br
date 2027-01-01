#!/usr/bin/env python3
"""
NegNLI Lens Analysis - Main Script

This script processes language models to analyze negation understanding
using the NegNLI dataset with controlled interventions.
"""

import torch

from config import Config
from model_utils import ModelHandler, get_nvidia_smi_output
from data_processing import DataProcessor, check_tokenizer_compatibility
from extraction import RepresentationExtractor


def main():
    """Main entry point for the NegNLI Lens analysis."""
    # Parse configuration
    config = Config.from_args()

    # Setup environment
    config.setup_environment()

    print("NegNLI Lens Analysis")
    print("=" * 50)
    print(f"Dataset: {config.dataset_name}")
    print(f"Cache directory: {config.cache_dir}")
    print(f"Output directory: {config.output_dir}")
    print(f"Number of samples: {config.n_samples or 'all'}")
    print(f"Batch size: {config.batch_size}")
    print(f"Prompt: {'zero-shot' if config.zero_shot else 'two-shot'}")
    print(f"Models to process: {len(config.models)}")
    for model in config.models:
        print(f"  - {model}")
    print()

    # Check GPU availability
    if torch.cuda.is_available():
        print("CUDA available - GPU information:")
        nvidia_output = get_nvidia_smi_output()
        if nvidia_output:
            print(nvidia_output)
    else:
        print("CUDA not available - running on CPU")

    # Check tokenizer compatibility if requested
    if config.check_tokenizers:
        check_tokenizer_compatibility(config.models)

    # Initialize components
    model_handler = ModelHandler(config.cache_dir)
    data_processor = DataProcessor(
        tokenizer=None,  # Will be set per model
        zero_shot=config.zero_shot,
    )
    analyzer = RepresentationExtractor(config, model_handler, data_processor)

    # Run analysis
    try:
        analyzer.run_analysis()
    except KeyboardInterrupt:
        print("\nAnalysis interrupted by user")


if __name__ == "__main__":
    main()
