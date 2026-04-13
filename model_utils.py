import gc
import shutil
import subprocess
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM



class ModelHandler:
    """Handles model loading, inference, and cleanup."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        # Set transformers logging to reduce noise
        transformers.logging.set_verbosity_error()

    def load_model_and_tokenizer(self, model_path: str):
        """Load model and tokenizer with appropriate settings."""
        # Handle different tokenizer requirements
        if model_path.startswith("allenai"):
            tokenizer = AutoTokenizer.from_pretrained(model_path, add_prefix_space=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_path)

        # Load model with optimized settings
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            cache_dir=self.cache_dir,
        )

        return model, tokenizer

    def cleanup_model(self, model):
        """Clean up model and free device memory."""
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def delete_model_cache(self, model_path: str):
        """Delete the cached model files from disk."""
        if not self.cache_dir:
            print("  No cache directory specified, skipping cache deletion")
            return

        cache_path = Path(self.cache_dir)
        if not cache_path.exists():
            print(f"  Cache directory does not exist: {cache_path}")
            return

        # Extract organization and model name from model_path (e.g., "meta-llama/Llama-3.2-1B")
        model_name_parts = model_path.replace("/", "--")

        # Find all directories matching this model in the cache
        # Hugging Face cache uses format: models--{org}--{model}
        model_cache_prefix = f"models--{model_name_parts}"

        deleted_count = 0
        for cached_model_dir in cache_path.glob(f"{model_cache_prefix}*"):
            if cached_model_dir.is_dir():
                shutil.rmtree(cached_model_dir, ignore_errors=True)
                if not cached_model_dir.exists():
                    print(f"  Deleted cache: {cached_model_dir.name}")
                    deleted_count += 1
                else:
                    print(f"  Warning: could not fully remove {cached_model_dir.name}")

        if deleted_count == 0:
            print(f"  No cached files found for {model_path}")

    def get_model_name(self, model_path: str) -> str:
        """Extract normalized model name from path."""
        return model_path.split("/")[-1].lower()


def get_nvidia_smi_output():
    """Get nvidia-smi output for GPU monitoring."""
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, check=True
        )
    except subprocess.CalledProcessError as e:
        print(f"Error running nvidia-smi: {e}")
        return None
    else:
        return result.stdout
