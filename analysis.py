"""Results analysis for NegNLI Lens.

Loads safetensors outputs from the extraction pipeline, computes accuracies
with bootstrap confidence intervals, calculates average treatment effects
(ATE), and generates CSV results and Altair visualizations.
"""

import argparse
import functools
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from scipy.stats import hmean
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from analysis_utils import bootstrap_ci, create_ate_plot, load_st_from_file

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NEGATION_TYPES = [
    "no_negation",
    "important_negation",
    "non_important_negation",
    "important_filler",
    "non_important_filler",
]

MODEL_FAMILIES = ["gemma-3", "olmo-2", "qwen3", "tucano"]

# Treatment effects: (column prefix, plot title label)
EFFECT_METRICS = [
    ("ate", "ATE (Mean Hidden Dim)"),
    ("shift", "Representation Shift"),
    ("logit", "Sim−Não Logit Effect"),
]

BASE_MODELS = [
    "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen3-8B-Base",
    "Qwen/Qwen3-14B-Base",
    "Qwen/Qwen3-30B-A3B-Base",
    "allenai/OLMo-2-0425-1B",
    "allenai/OLMo-2-1124-7B",
    "allenai/OLMo-2-1124-13B",
    "allenai/OLMo-2-0325-32B",
    "TucanoBR/Tucano-2b4",
    "google/gemma-3-1b-pt",
    "google/gemma-3-4b-pt",
    "google/gemma-3-12b-pt",
    "google/gemma-3-27b-pt",
]

INSTRUCT_MODELS = [
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-30B-A3B",
    "allenai/OLMo-2-0425-1B-SFT",
    "allenai/OLMo-2-1124-7B-Instruct",
    "allenai/OLMo-2-1124-13B-Instruct",
    "allenai/OLMo-2-0325-32B-Instruct",
    "TucanoBR/Tucano-2b4-Instruct",
    "google/gemma-3-1b-it",
    "google/gemma-3-4b-it",
    "google/gemma-3-12b-it",
    "google/gemma-3-27b-it",
]

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def normalize_model_name(model_name: str) -> str:
    """Normalize 'Qwen/Qwen3-1.7B-Base' to 'qwen3-1.7b-base'."""
    return model_name.split("/")[-1].lower()


def get_human_readable_model_name(model_name: str) -> str:
    """Convert 'Qwen/Qwen3-1.7B-Base' to 'Qwen3 1.7B Base'."""
    base_name = model_name.split("/")[1]
    parts = base_name.replace("-", " ").split()
    formatted = []
    for part in parts[1:]:
        formatted.append(part.capitalize() if len(part) > 3 else part.upper())
    return f"{parts[0]} {' '.join(formatted)}"


def make_logits_filename(model_name: str, negation_type: str) -> str:
    return f"logits_{negation_type}_{model_name}.safetensors"


def make_hidden_states_filename(model_name: str, negation_type: str) -> str:
    return f"last_hidden_states_{negation_type}_{model_name}.safetensors"


@functools.cache
def get_answer_token_ids(model_name: str) -> tuple[int, int]:
    """Token ids for "Sim" and "Não" from the model's tokenizer."""
    kwargs = {}
    if model_name.startswith("allenai"):
        kwargs["add_prefix_space"] = True
    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)

    sim_token_ids = tokenizer.encode("Sim", add_special_tokens=False)
    assert len(sim_token_ids) == 1, (
        f"Expected single token for 'Sim', got {sim_token_ids}"
    )
    nao_token_ids = tokenizer.encode("Não", add_special_tokens=False)
    assert len(nao_token_ids) == 1, (
        f"Expected single token for 'Não', got {nao_token_ids}"
    )
    return sim_token_ids[0], nao_token_ids[0]


def load_predictions(
    file_name: str, input_dir: str, model_name: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load next-token predictions and answer logits from a logits file.

    Supports both extraction output formats:

    - compact: ``topk_ids`` sorted by logit (the argmax is column 0), the
      ``answer_token_ids`` for "Sim"/"Não" used at extraction time and their
      ``answer_logits``;
    - full: a single ``logits`` tensor over the whole vocabulary, in which case
      the answer token ids come from the tokenizer.

    Returns ``(next_token_ids, answer_token_ids, answer_logits)``, where
    ``answer_logits`` has shape ``(n, 2)`` with columns ("Sim", "Não").
    """
    data = load_file(str(Path(input_dir) / file_name))
    if "topk_ids" in data:
        return (
            data["topk_ids"][:, 0],
            data["answer_token_ids"],
            data["answer_logits"].float(),
        )
    answer_token_ids = torch.tensor(get_answer_token_ids(model_name))
    logits = data["logits"]
    return (
        torch.argmax(logits, dim=-1),
        answer_token_ids,
        logits[:, answer_token_ids].float(),
    )


def load_model_tensors(
    model_name: str, input_dir: str, device: torch.device
) -> dict[str, dict[str, torch.Tensor]]:
    """Load predictions, answer logits and hidden states for a single model.

    Returns a nested dict keyed by negation type, each containing
    ``"next_token_ids"``, ``"answer_token_ids"``, ``"answer_logits"`` and
    ``"hidden_states"``.
    """
    normalized_name = normalize_model_name(model_name)
    tensors: dict[str, dict[str, torch.Tensor]] = {}
    for neg_type in NEGATION_TYPES:
        next_token_ids, answer_token_ids, answer_logits = load_predictions(
            make_logits_filename(normalized_name, neg_type), input_dir, model_name
        )
        hidden = load_st_from_file(
            make_hidden_states_filename(normalized_name, neg_type), input_dir
        ).to(device)
        tensors[neg_type] = {
            "next_token_ids": next_token_ids.to(device),
            "answer_token_ids": answer_token_ids,
            "answer_logits": answer_logits.to(device),
            "hidden_states": hidden.float(),
        }
    return tensors


def load_row_groups(
    normalized_name: str, input_dir: str, base_ids: pd.Series | None
) -> np.ndarray | None:
    """Cluster label (``base_id``) for each output row, for the cluster bootstrap.

    Rows derived from the same base item (e.g. both clause orders) are not
    independent, so confidence intervals resample whole base items. Returns
    ``None`` (plain row bootstrap) when the dataset or row ids are unavailable.
    """
    ids_file = Path(input_dir) / f"sentence_pair_ids_{normalized_name}.safetensors"
    if base_ids is None or not ids_file.exists():
        return None
    sentence_pair_ids = load_file(str(ids_file))["sentence_pair_ids"].numpy()
    return base_ids.loc[sentence_pair_ids].to_numpy()


def compute_accuracy(
    next_token_ids: torch.Tensor,
    target_token_id: int,
    device: torch.device,
    groups: np.ndarray | None = None,
) -> tuple[torch.Tensor, np.floating, np.floating, np.floating]:
    """Compute accuracy with bootstrap confidence interval.

    Returns ``(correctness_mask, mean, ci_low, ci_high)``.
    """
    correctness = (next_token_ids == target_token_id).float().to(device)
    mean, ci_low, ci_high = bootstrap_ci(correctness, groups=groups)
    return correctness, mean, ci_low, ci_high


def effect_columns(prefix: str, importance: str, values, groups) -> dict:
    """Bootstrap an effect and return it as ``{prefix}_{importance}_*`` columns."""
    mean, ci_low, ci_high = bootstrap_ci(values, groups=groups)
    return {
        f"{prefix}_{importance}_mean": mean,
        f"{prefix}_{importance}_ci_low": ci_low,
        f"{prefix}_{importance}_ci_high": ci_high,
    }


def check_inputs(models: list[str], input_dir: str) -> None:
    """Exit before any computation if a requested model lacks extraction files."""
    missing = {}
    for model in models:
        name = normalize_model_name(model)
        files = [
            make_filename(name, neg_type)
            for neg_type in NEGATION_TYPES
            for make_filename in (make_logits_filename, make_hidden_states_filename)
        ]
        absent = [f for f in files if not (Path(input_dir) / f).exists()]
        if absent:
            missing[model] = (len(absent), len(files))
    if missing:
        lines = [f"  {m}: {n} of {total} files" for m, (n, total) in missing.items()]
        raise SystemExit(
            f"Missing extraction outputs in {input_dir} for {len(missing)} of "
            f"{len(models)} models:\n" + "\n".join(lines) + "\n"
            "Run main.py for these models, or pass --models with only the models "
            "you extracted."
        )


# ---------------------------------------------------------------------------
# Processing functions
# ---------------------------------------------------------------------------


def process_single_model(
    model_name: str,
    input_dir: str,
    device: torch.device,
    base_ids: pd.Series | None = None,
) -> dict:
    """Run the full analysis for a single model and return its results dict.

    Three treatment effects are computed for each negation position, each as
    (negation − original) minus (filler − original), so the filler controls for
    inserting a word:

    - ``ate``: change in the mean over hidden dimensions of the final hidden
      state (the original measure; its sign and scale are not comparable across
      models);
    - ``shift``: change in the L2 distance of the final hidden state from the
      original, normalized by the model's mean hidden-state norm;
    - ``logit``: change in the "Sim" − "Não" logit gap (log-odds of the two
      answers). Correct behavior is negative for important negation (towards
      "Não") and zero for unimportant negation.
    """
    normalized_name = normalize_model_name(model_name)

    # Load tensors
    tensors = load_model_tensors(model_name, input_dir, device)
    groups = load_row_groups(normalized_name, input_dir, base_ids)

    def hidden(neg_type):
        return tensors[neg_type]["hidden_states"]

    def answer_gap(neg_type):
        logits = tensors[neg_type]["answer_logits"]
        return logits[:, 0] - logits[:, 1]

    no_neg_hs = hidden("no_negation")
    scale = no_neg_hs.norm(dim=-1).mean()

    def shift(neg_type):
        return (hidden(neg_type) - no_neg_hs).norm(dim=-1) / scale

    effects = {}
    for importance in ["important", "non_important"]:
        negation, filler = f"{importance}_negation", f"{importance}_filler"
        ite_mean_dim = torch.mean(hidden(negation) - no_neg_hs, dim=-1) - torch.mean(
            hidden(filler) - no_neg_hs, dim=-1
        )
        effects |= effect_columns("ate", importance, ite_mean_dim, groups)
        effects |= effect_columns(
            "shift", importance, shift(negation) - shift(filler), groups
        )
        effects |= effect_columns(
            "logit", importance, answer_gap(negation) - answer_gap(filler), groups
        )

    # --- Predictions ---
    next_ids_no_neg = tensors["no_negation"]["next_token_ids"]
    next_ids_imp_neg = tensors["important_negation"]["next_token_ids"]
    next_ids_nonimp_neg = tensors["non_important_negation"]["next_token_ids"]
    sim_token_id, nao_token_id = tensors["no_negation"]["answer_token_ids"].tolist()

    # --- Accuracies ---
    _, acc_no_neg, acc_no_neg_lo, acc_no_neg_hi = compute_accuracy(
        next_ids_no_neg, sim_token_id, device, groups
    )
    is_correct_imp_neg, acc_imp_neg, acc_imp_neg_lo, acc_imp_neg_hi = compute_accuracy(
        next_ids_imp_neg, nao_token_id, device, groups
    )
    is_correct_nonimp_neg, acc_nonimp_neg, acc_nonimp_neg_lo, acc_nonimp_neg_hi = (
        compute_accuracy(next_ids_nonimp_neg, sim_token_id, device, groups)
    )

    # Harmonic mean of the three accuracies
    if acc_no_neg > 0 and acc_imp_neg > 0 and acc_nonimp_neg > 0:
        accuracy_harmonic_mean = hmean([acc_no_neg, acc_imp_neg, acc_nonimp_neg])
    else:
        accuracy_harmonic_mean = 0.0

    return {
        "accuracy_harmonic_mean": accuracy_harmonic_mean,
        "accuracy_no_negation": acc_no_neg,
        "accuracy_no_negation_ci_low": acc_no_neg_lo,
        "accuracy_no_negation_ci_high": acc_no_neg_hi,
        "accuracy_important_negation": acc_imp_neg,
        "accuracy_important_negation_ci_low": acc_imp_neg_lo,
        "accuracy_important_negation_ci_high": acc_imp_neg_hi,
        "accuracy_non_important_negation": acc_nonimp_neg,
        "accuracy_non_important_negation_ci_low": acc_nonimp_neg_lo,
        "accuracy_non_important_negation_ci_high": acc_nonimp_neg_hi,
        **effects,
        "n_correct_important": int(is_correct_imp_neg.sum().item()),
        "n_incorrect_important": int((1 - is_correct_imp_neg).sum().item()),
        "n_correct_non_important": int(is_correct_nonimp_neg.sum().item()),
        "n_incorrect_non_important": int((1 - is_correct_nonimp_neg).sum().item()),
        "bootstrap_unit": "base_id" if groups is not None else "row",
    }


def build_results_dataframes(
    results: dict,
    base_models: list[str],
    instruct_models: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the main results DataFrame and split into pretrained / instruct."""
    results_df = pd.DataFrame(results).T

    # Build a lookup from normalized name -> original name
    all_models = base_models + instruct_models
    normalized_to_original = {normalize_model_name(m): m for m in all_models}

    tmp_df = results_df.reset_index(names="model")

    # Model family
    model_family = tmp_df["model"].apply(
        lambda x: next((f for f in MODEL_FAMILIES if f in x), None)
    )
    model_family = (
        model_family.str.title().str.replace("-", " ").str.replace("Qwen3", "Qwen 3")
    )
    tmp_df.insert(0, "model_family", model_family)

    # Model size
    model_size = (
        tmp_df["model"].str.extract(r"(\d+(?:\.\d+)?b)")[0].str.replace("b", "")
    )
    tmp_df.insert(2, "model_size", model_size)

    # Split
    normalized_base = [normalize_model_name(m) for m in base_models]
    normalized_instruct = [normalize_model_name(m) for m in instruct_models]
    pretrained_df = tmp_df[tmp_df["model"].isin(normalized_base)].copy()
    instruct_df = tmp_df[tmp_df["model"].isin(normalized_instruct)].copy()

    # Human-readable names
    readable_names = {
        n: get_human_readable_model_name(o) for n, o in normalized_to_original.items()
    }
    pretrained_df["model"] = pretrained_df["model"].map(readable_names)
    instruct_df["model"] = instruct_df["model"].map(readable_names)

    return results_df, pretrained_df, instruct_df


def generate_plots(
    pretrained_df: pd.DataFrame,
    instruct_df: pd.DataFrame,
    output_dir: str,
) -> dict:
    """Generate plots for every treatment effect and return them as a dict."""
    charts = {}
    for metric, metric_label in EFFECT_METRICS:
        for model_type, df in [
            ("instruct", instruct_df),
            ("pretrained", pretrained_df),
        ]:
            for importance in ["important", "non_important"]:
                is_post_trained = model_type == "instruct"
                chart = create_ate_plot(
                    df,
                    model_type,
                    importance,
                    is_post_trained,
                    output_dir,
                    metric=metric,
                    metric_label=metric_label,
                )
                charts[f"{metric}_{model_type}_{importance}"] = chart
    save_grid_pdfs(charts, output_dir)
    return charts


def save_grid_pdfs(charts: dict, output_dir: str) -> None:
    """Save each effect's four plots as one 2x2 vector PDF.

    Rows are pretrained and post-trained models; columns are important and
    unimportant negation. Each panel keeps its own x-axis scale.
    """
    for metric, _ in EFFECT_METRICS:
        rows = [
            alt.hconcat(
                *(
                    charts[f"{metric}_{model_type}_{importance}"]
                    for importance in ["important", "non_important"]
                )
            )
            for model_type in ["pretrained", "instruct"]
        ]
        alt.vconcat(*rows).save(f"{output_dir}/{metric}_grid.pdf")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NegNLI Lens Results Analysis")
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing safetensors files from extraction",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory for results CSV and plots (default: output)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=BASE_MODELS + INSTRUCT_MODELS,
        default=BASE_MODELS + INSTRUCT_MODELS,
        metavar="MODEL",
        help="Models to analyze (default: all models in the paper)",
    )
    parser.add_argument(
        "--dataset-file",
        help="Dataset CSV used for extraction; enables bootstrapping by base_id",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = args.models
    check_inputs(models, args.input_dir)

    base_ids = None
    if args.dataset_file:
        dataset = pd.read_csv(args.dataset_file)
        absent = {"sentence_pair_id", "base_id"} - set(dataset.columns)
        if absent:
            raise SystemExit(
                f"{args.dataset_file} has no {', '.join(sorted(absent))} column; "
                "omit --dataset-file to bootstrap rows instead of base items."
            )
        base_ids = dataset.set_index("sentence_pair_id")["base_id"]
    else:
        print("No --dataset-file given: bootstrapping rows, not base items")

    results = {}
    for model_name in tqdm(models, desc="Processing models"):
        normalized = normalize_model_name(model_name)
        tqdm.write(f"Processing {normalized}...")
        results[normalized] = process_single_model(
            model_name, args.input_dir, device, base_ids
        )
        tqdm.write(f"  ✓ Completed {normalized}")

    results_df, pretrained_df, instruct_df = build_results_dataframes(
        results, BASE_MODELS, INSTRUCT_MODELS
    )

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path / "results.csv")

    plots_dir = str(output_path / "plots")
    generate_plots(pretrained_df, instruct_df, plots_dir)

    print(f"\nResults saved to {output_path / 'results.csv'}")
    print(f"Plots saved to {plots_dir}/")


if __name__ == "__main__":
    main()
