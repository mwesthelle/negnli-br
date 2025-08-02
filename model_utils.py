"""Model utilities for NegNLI Lens analysis."""
import subprocess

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
        """Clean up model and free GPU memory."""
        del model
        torch.cuda.empty_cache()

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
