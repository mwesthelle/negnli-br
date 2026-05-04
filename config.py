import argparse
import os
from pathlib import Path


class Config:
    """Configuration class to handle all configurable parameters."""

    def __init__(self):
        self.dataset_name: str = "hapaxlegomenon/NegNLI-BR"
        self.cache_dir: str = ""
        self.output_dir: str = ""
        self.hf_token: str | None = None
        self.n_samples: int | None = None
        self.batch_size: int = 4
        self.models: list[str] = []
        self.check_tokenizers: bool = False
        self.two_shot: bool = True

    @property
    def prompt_suffix(self) -> str:
        """Filename suffix reflecting the prompting strategy."""
        return "two-shot" if self.two_shot else "zero-shot"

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
            "--batch-size", type=int, default=4, help="Batch size for processing"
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
            "--two-shot",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Use two-shot prompting (default). Pass --no-two-shot for zero-shot.",
        )
        args = parser.parse_args()

        config = cls()
        config.dataset_name = args.dataset
        config.cache_dir = args.cache_dir
        config.output_dir = args.output_dir
        config.hf_token = args.hf_token or os.getenv("HF_TOKEN")
        config.n_samples = args.n_samples
        config.batch_size = args.batch_size
        config.models = args.models
        config.check_tokenizers = args.check_tokenizers
        config.two_shot = args.two_shot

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
