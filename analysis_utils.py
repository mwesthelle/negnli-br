import os

import altair as alt
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from safetensors.torch import load_file


def load_st_from_file(file_name: str, base_path: str) -> torch.Tensor:
    """Load a single tensor from a safetensors file.

    Each safetensors file produced by the extraction pipeline contains exactly
    one key. This helper loads the file and returns that tensor.
    """
    full_path = os.path.join(base_path, file_name)
    data = load_file(full_path)
    key = next(iter(data))
    return data[key]


def bootstrap_ci(
    tensor: torch.Tensor,
    n_samples: int = 1000,
    ci: int = 95,
    groups: npt.NDArray[np.intp] | None = None,
):
    """Compute bootstrap confidence intervals for a tensor.

    Args:
        tensor (torch.Tensor): 1-D tensor of numeric values to sample from.
        n_samples (int): Number of bootstrap samples to draw. Default is 1000.
        ci (float): Confidence interval percentage (e.g., 95 for 95%). Default is 95.
        groups (np.ndarray | None): Optional cluster label per element. When
            given, whole clusters are resampled (cluster bootstrap), so rows
            derived from the same item are not treated as independent.

    Returns:
        tuple: A 3-tuple (mean, lower, upper) where
            mean (float): The mean of the bootstrap sample means.
            lower (float): The lower bound of the confidence interval.
            upper (float): The upper bound of the confidence interval.
    """
    data = tensor.cpu().type(torch.float32).numpy()
    if groups is not None:
        codes = np.unique(groups, return_inverse=True)[1]
        sums = np.bincount(codes, weights=data)
        counts = np.bincount(codes)
        rng = np.random.default_rng()
        idx = rng.integers(0, len(sums), size=(n_samples, len(sums)))
        means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        lower = np.percentile(means, (100 - ci) / 2)
        upper = np.percentile(means, 100 - (100 - ci) / 2)
        return np.mean(means), lower, upper

    means = []
    for _ in range(n_samples):
        sample = np.random.choice(data, size=len(data), replace=True)
        means.append(sample.mean())
    lower = np.percentile(means, (100 - ci) / 2)
    upper = np.percentile(means, 100 - (100 - ci) / 2)
    return np.mean(means), lower, upper


def create_ate_plot(
    df, model_type, importance, is_post_trained=False, output_dir="plots"
):
    """Create and save an ATE (Average Treatment Effect) plot.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the model results with ATE columns.
    model_type : str
        Type of model ('instruct' or 'pretrained').
    importance : str
        Negation importance ('important' or 'non_important').
    is_post_trained : bool
        Whether models are post-trained (affects title).
    output_dir : str
        Directory to save the plots.
    """
    os.makedirs(output_dir, exist_ok=True)

    plot_df = df.copy()
    plot_df["pair_id"] = [i % 2 for i in range(len(plot_df))]

    # Set up y-axis ordering
    y_axis_order = plot_df["model"].tolist()
    y_encoding = alt.Y(
        "model:N",
        sort=y_axis_order,
        title=None,
        axis=alt.Axis(
            labelFontSize=14,
            labelFontWeight="bold",
            titleFontSize=16,
        ),
    )

    # Zero reference line
    zero_line = (
        alt.Chart(pd.DataFrame({"zero": [0]}))
        .mark_rule(color="dimgray", strokeWidth=1.5, strokeDash=[4, 2])
        .encode(x="zero:Q")
    )

    # Background stripes for readability
    stripes = (
        alt.Chart(plot_df)
        .mark_rect(opacity=0.7)
        .encode(
            y=y_encoding,
            color=alt.condition(
                alt.datum.pair_id == 0, alt.value("#e0e0e0"), alt.value("transparent")
            ),
        )
    )

    # Determine column names based on parameters
    mean_col = f"ate_{importance}_mean"
    ci_low_col = f"ate_{importance}_ci_low"
    ci_high_col = f"ate_{importance}_ci_high"

    # Calculate scale domain
    ci_min = plot_df[ci_low_col].min()
    ci_max = plot_df[ci_high_col].max()

    # Confidence interval rules
    ci_rule = (
        alt.Chart(plot_df)
        .mark_rule(size=2)
        .encode(
            x=alt.X(
                f"{ci_low_col}:Q",
                title=None,
                scale=alt.Scale(domain=[ci_min, ci_max]),
                axis=alt.Axis(labelFontSize=14),
            ),
            x2=f"{ci_high_col}:Q",
            y=y_encoding,
            tooltip=[
                "model",
                alt.Tooltip(mean_col, format=".5f", title="Mean"),
                alt.Tooltip(ci_low_col, format=".5f", title="CI Low"),
                alt.Tooltip(ci_high_col, format=".5f", title="CI High"),
            ],
        )
    )

    # Mean points
    mean_point = (
        alt.Chart(plot_df)
        .mark_point(filled=True, color="red", size=60)
        .encode(x=f"{mean_col}:Q", y=y_encoding)
    )

    # Combine layers
    importance_label = importance.replace("non_", "un").title()
    qualifier = "(Post-trained)" if is_post_trained else "(Pre-trained)"
    title = f"ATE {importance_label} Negation {qualifier}"

    chart = (stripes + ci_rule + mean_point + zero_line).properties(
        title=alt.TitleParams(
            text=title,
            fontSize=18,
            fontWeight="bold",
        ),
        width=400,
        height=max(300, len(plot_df) * 20),
    )

    # Save the plot
    filename = f"{output_dir}/ate_{model_type}_{importance}.png"
    chart.save(filename, ppi=300)

    return chart
