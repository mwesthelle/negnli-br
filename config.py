import argparse
import os
from pathlib import Path


class Config:
    """Configuration class to handle all configurable parameters."""

    def __init__(self):
        self.dataset_name: str = "hapaxlegomenon/NegNLI-BR"
        self.dataset_file: str | None = None
        self.cache_dir: str = ""
        self.output_dir: str = ""
        self.hf_token: str | None = None
        self.n_samples: int | None = None
        self.batch_size: int = 128
        self.models: list[str] = []
        self.check_tokenizers: bool = False
        self.resume: bool = False
        self.zero_shot: bool = False

    @classmethod
    def from_args(cls):
        """Create configuration from command line arguments."""
        parser = argparse.ArgumentParser(description="NegNLI Lens Analysis")
        parser.add_argument(
            "--dataset",
            default="hapaxlegomenon/NegNLI-BR",
            help="HuggingFace dataset name (default: hapaxlegomenon/NegNLI-BR)",
        )
        parser.add_argument(
            "--dataset-file",
            help="Local CSV file to use instead of the HuggingFace dataset",
        )
        parser.add_argument(
            "--cache-dir", required=True, help="Directory for HuggingFace cache"
        )
        parser.add_argument(
            "--output-dir", required=True, help="Output directory for results"
        )
        parser.add_argument("--hf-token", help="HuggingFace token (env var: HF_TOKEN)")
        parser.add_argument(
            "--n-samples", type=int, default=None, help="Number of samples to process (default: full dataset)"
        )
        parser.add_argument(
            "--batch-size",
            type=int,
            default=128,
            help="Largest batch size; halved automatically when memory runs out",
        )
        parser.add_argument(
            "--models", nargs="+", required=True, help="List of model names to process"
        )
        parser.add_argument(
            "--check-tokenizers",
            action="store_true",
            help="Check tokenizer compatibility",
        )
        parser.add_argument(
            "--resume",
            action="store_true",
            help="Skip models whose output files already exist",
        )
        parser.add_argument(
            "--zero-shot",
            action="store_true",
            help="Leave the two solved examples out of the prompt; "
            "outputs go to OUTPUT_DIR/zero-shot",
        )
        args = parser.parse_args()

        config = cls()
        config.dataset_name = args.dataset
        config.dataset_file = args.dataset_file
        config.cache_dir = args.cache_dir
        config.output_dir = args.output_dir
        config.hf_token = args.hf_token or os.getenv("HF_TOKEN")
        config.n_samples = args.n_samples
        config.batch_size = args.batch_size
        config.models = args.models
        config.check_tokenizers = args.check_tokenizers
        config.resume = args.resume
        config.zero_shot = args.zero_shot
        if config.zero_shot:
            # A separate folder: file names are the same for both prompts
            config.output_dir = str(Path(args.output_dir) / "zero-shot")

        return config

    def setup_environment(self):
        """Setup environment variables for HuggingFace."""
        if self.hf_token:
            os.environ["HF_TOKEN"] = self.hf_token

        cache_path = Path(self.cache_dir)
        os.environ["HF_DATASETS_CACHE"] = str(cache_path / "datasets")
        os.environ["TRANSFORMERS_CACHE"] = str(cache_path / "transformers")
        os.environ["HF_HOME"] = str(cache_path)
        os.environ["HF_HUB_CACHE"] = str(cache_path / "hub")

        # Create output directory
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
