"""Two-shot vs zero-shot ablation: does the two-shot prompt help post-trained models more?

Compares extraction outputs of the same models and rows under both prompts. The
quantity of interest is a difference in differences:

    (two-shot - zero-shot) for the post-trained model
    minus (two-shot - zero-shot) for its base model

Two accuracies are reported, because without examples a model may fail to answer
in the expected format even when it prefers the right answer:

- ``top1``: the most likely next token is the right answer (as in analysis.py);
- ``forced``: the right answer scores higher than the wrong one, whatever else the
  model would rather say. Ties count as half.

``answer_mass`` is the probability given to the two answer tokens together, which
shows how well the model follows the format.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

from analysis import (
    BASE_MODELS,
    INSTRUCT_MODELS,
    make_logits_filename,
    normalize_model_name,
)

# Condition -> column of the right answer in answer_logits ("Sim", "Não")
CONDITIONS = {"no_negation": 0, "important_negation": 1, "non_important_negation": 0}
METRICS = [*CONDITIONS, "harmonic_mean"]
SCORES = ["top1", "forced"]


def load_scores(model: str, input_dir: Path) -> dict[str, np.ndarray]:
    """Per-row scores of a model, each with one column per condition."""
    name = normalize_model_name(model)
    columns = {"top1": [], "forced": [], "answer_mass": []}
    for condition, gold in CONDITIONS.items():
        data = load_file(str(input_dir / make_logits_filename(name, condition)))
        gap = data["answer_logits"][:, gold] - data["answer_logits"][:, 1 - gold]
        columns["top1"].append(data["topk_ids"][:, 0] == data["answer_token_ids"][gold])
        columns["forced"].append((gap > 0).double() + 0.5 * (gap == 0).double())
        log_mass = torch.logsumexp(data["answer_logits"], dim=1) - data["logsumexp"]
        columns["answer_mass"].append(log_mass.exp())
    return {k: torch.stack(v, dim=1).double().numpy() for k, v in columns.items()}


def load_row_ids(model: str, input_dir: Path) -> np.ndarray:
    file = input_dir / f"sentence_pair_ids_{normalize_model_name(model)}.safetensors"
    return load_file(str(file))["sentence_pair_ids"].numpy()


def bootstrap_weights(groups: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Cluster counts per resample, after a first row of ones (the full sample)."""
    n = groups.max() + 1
    rng = np.random.default_rng(seed)
    resamples = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
    return np.vstack([np.ones(n), resamples])


def accuracies(rows: np.ndarray, groups: np.ndarray, weights: np.ndarray):
    """Accuracy per resample (rows) and metric (columns, see METRICS)."""
    sums = np.stack([np.bincount(groups, weights=c) for c in rows.T], axis=1)
    acc = (weights @ sums) / (weights @ np.bincount(groups))[:, None]
    with np.errstate(divide="ignore"):
        hmean = acc.shape[1] / (1 / acc).sum(axis=1)
    return np.column_stack([acc, hmean])


def summarize(values: np.ndarray) -> dict[str, float]:
    """Full-sample estimate (first value) and 95% percentile interval."""
    low, high = np.percentile(values[1:], [2.5, 97.5])
    return {"estimate": values[0], "ci_low": low, "ci_high": high}


def compare(two_dir: Path, zero_dir: Path, pairs, base_ids, n_boot=2000, seed=0):
    """Return the per-model table and the base vs post-trained table."""
    first_ids = load_row_ids(pairs[0][0], two_dir)
    for model in [m for pair in pairs for m in pair]:
        for folder in (two_dir, zero_dir):
            if not np.array_equal(load_row_ids(model, folder), first_ids):
                raise SystemExit(f"{model} in {folder} has different rows or order")
    groups = np.unique(base_ids.loc[first_ids].to_numpy(), return_inverse=True)[1]
    weights = bootstrap_weights(groups, n_boot, seed)

    model_rows, pair_rows, all_interactions = [], [], {s: [] for s in SCORES}
    for base, post in pairs:
        benefit = {}
        for stage, model in (("base", base), ("post-trained", post)):
            two, zero = load_scores(model, two_dir), load_scores(model, zero_dir)
            for score in SCORES:
                acc_two = accuracies(two[score], groups, weights)
                acc_zero = accuracies(zero[score], groups, weights)
                benefit[stage, score] = acc_two - acc_zero
                for j, metric in enumerate(METRICS):
                    row = {"model": model, "stage": stage, "score": score}
                    row |= {"metric": metric, "two_shot": acc_two[0, j]}
                    row |= {"zero_shot": acc_zero[0, j]}
                    row |= summarize(benefit[stage, score][:, j])
                    if metric in CONDITIONS:
                        row["answer_mass_two_shot"] = two["answer_mass"][:, j].mean()
                        row["answer_mass_zero_shot"] = zero["answer_mass"][:, j].mean()
                    model_rows.append(row)
        for score in SCORES:
            interaction = benefit["post-trained", score] - benefit["base", score]
            all_interactions[score].append(interaction)
            for j, metric in enumerate(METRICS):
                row = {"base_model": base, "post_trained_model": post, "score": score}
                row |= {"metric": metric} | summarize(interaction[:, j])
                pair_rows.append(row)
    for score in SCORES:
        mean = np.mean(all_interactions[score], axis=0)
        positive = np.sum([x[0] > 0 for x in all_interactions[score]], axis=0)
        for j, metric in enumerate(METRICS):
            row = {"base_model": "MEAN", "post_trained_model": "MEAN", "score": score}
            row |= {"metric": metric} | summarize(mean[:, j])
            pair_rows.append(row | {"pairs_above_zero": f"{positive[j]}/{len(pairs)}"})
    return pd.DataFrame(model_rows), pd.DataFrame(pair_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--two-shot-dir", required=True, type=Path)
    parser.add_argument("--zero-shot-dir", required=True, type=Path)
    parser.add_argument(
        "--dataset-file", required=True, help="Dataset CSV used for both extractions"
    )
    parser.add_argument("--output-dir", default="output", type=Path)
    args = parser.parse_args()

    base_ids = pd.read_csv(args.dataset_file).set_index("sentence_pair_id")["base_id"]
    # Both lists are in the same order: each base model next to its post-trained one
    pairs = list(zip(BASE_MODELS, INSTRUCT_MODELS, strict=True))
    models_df, pairs_df = compare(
        args.two_shot_dir, args.zero_shot_dir, pairs, base_ids
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    models_df.to_csv(args.output_dir / "prompt_ablation_models.csv", index=False)
    pairs_df.to_csv(args.output_dir / "prompt_ablation_pairs.csv", index=False)

    means = pairs_df[pairs_df["base_model"] == "MEAN"].drop(
        columns=["base_model", "post_trained_model"]
    )
    print("Extra two-shot benefit for post-trained models, mean over model pairs")
    print("(positive: the examples help post-trained models more than base models)")
    print(means.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
