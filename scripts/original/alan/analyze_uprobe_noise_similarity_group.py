"""
Aggregate per-session UPROBE noise-versus-tone depth-profile results.

Primary group measurement
-------------------------
Pearson correlation between the event-15 noise depth profile and the mean
tone-evoked depth profile for each penetration.

The group plot also indicates whether each penetration had a clearly separated
highest-response tone according to the per-session top-two response criterion.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_summary(path: Path) -> dict:
    """Load one per-session UPROBE noise-similarity summary."""
    data = np.load(
        path,
        allow_pickle=True,
    )

    def scalar(name, cast=float):
        if name not in data.files:
            raise KeyError(
                f"{path} is missing required field: {name}"
            )

        return cast(
            np.asarray(data[name]).item()
        )

    return {
        "path": path,
        "session_id": path.name.split(
            "_uprobe_noise_similarity_summary"
        )[0],

        "noise_mean_tone_correlation": scalar(
            "noise_mean_tone_correlation"
        ),

        "numerical_best_tone_event": scalar(
            "numerical_best_tone_event",
            int,
        ),

        "numerical_best_tone_score": scalar(
            "numerical_best_tone_score"
        ),

        "second_best_tone_event": scalar(
            "second_best_tone_event",
            int,
        ),

        "second_best_tone_score": scalar(
            "second_best_tone_score"
        ),

        "top_two_relative_margin": scalar(
            "top_two_relative_margin"
        ),

        "clear_best_min_margin": scalar(
            "clear_best_min_margin"
        ),

        "has_clear_best_tone": scalar(
            "has_clear_best_tone",
            bool,
        ),

        "effective_tone_events": np.asarray(
            data["effective_tone_events"],
            dtype=int,
        ),

        "raw_noise_tone_correlations": np.asarray(
            data["raw_noise_tone_correlations"],
            dtype=float,
        ),

        "responsive_channels": np.asarray(
            data["responsive_channels"],
            dtype=int,
        ),
    }


def bootstrap_mean_ci(
    values,
    confidence=0.95,
    n_boot=10000,
    seed=0,
):
    """
    Percentile bootstrap confidence interval for the mean correlation.
    """
    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    if values.size == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0,
        values.size,
        size=(
            n_boot,
            values.size,
        ),
    )

    means = np.mean(
        values[indices],
        axis=1,
    )

    alpha = 1.0 - confidence

    return tuple(
        np.quantile(
            means,
            [
                alpha / 2.0,
                1.0 - alpha / 2.0,
            ],
        )
    )


def exact_sign_flip_pvalue(
    values,
) -> float:
    """
    Exact two-sided sign-flip test of whether the mean Fisher-z-transformed
    correlation differs from zero.

    Penetrations are treated as the observational units.
    """
    correlations = np.asarray(
        values,
        dtype=float,
    )

    correlations = correlations[
        np.isfinite(correlations)
    ]

    if correlations.size == 0:
        return np.nan

    if correlations.size > 20:
        raise ValueError(
            "Exact enumeration is limited to 20 observations"
        )

    clipped = np.clip(
        correlations,
        -0.999999,
        0.999999,
    )

    fisher_z = np.arctanh(
        clipped
    )

    observed = abs(
        float(
            np.mean(fisher_z)
        )
    )

    n_permutations = (
        1 << fisher_z.size
    )

    n_extreme = 0

    for bits in range(
        n_permutations
    ):
        signs = np.asarray(
            [
                1.0
                if bits & (1 << index)
                else -1.0
                for index in range(
                    fisher_z.size
                )
            ]
        )

        permuted = abs(
            float(
                np.mean(
                    fisher_z * signs
                )
            )
        )

        if permuted >= observed - 1e-12:
            n_extreme += 1

    return (
        n_extreme
        / n_permutations
    )


def monkey_from_session(
    session_id: str,
) -> str:
    """
    Infer the animal label from the session prefix.

    This assumes cr* and sd* correspond to the two animals.
    """
    session_id = str(
        session_id
    ).lower()

    if session_id.startswith("cr"):
        return "Monkey 1"

    if session_id.startswith("sd"):
        return "Monkey 2"

    return "Unknown"


def save_session_csv(
    summaries,
    output_path: Path,
) -> None:
    """Save one row per UPROBE penetration."""
    fields = [
        "session_id",
        "monkey",
        "noise_mean_tone_correlation",
        "numerical_best_tone_event",
        "second_best_tone_event",
        "top_two_relative_margin",
        "clear_best_min_margin",
        "has_clear_best_tone",
        "effective_tone_events",
        "responsive_channels",
    ]

    with output_path.open(
        "w",
        newline="",
    ) as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=fields,
        )

        writer.writeheader()

        for summary in summaries:
            writer.writerow(
                {
                    "session_id": (
                        summary[
                            "session_id"
                        ]
                    ),

                    "monkey": monkey_from_session(
                        summary[
                            "session_id"
                        ]
                    ),

                    "noise_mean_tone_correlation": (
                        summary[
                            "noise_mean_tone_correlation"
                        ]
                    ),

                    "numerical_best_tone_event": (
                        summary[
                            "numerical_best_tone_event"
                        ]
                    ),

                    "second_best_tone_event": (
                        summary[
                            "second_best_tone_event"
                        ]
                    ),

                    "top_two_relative_margin": (
                        summary[
                            "top_two_relative_margin"
                        ]
                    ),

                    "clear_best_min_margin": (
                        summary[
                            "clear_best_min_margin"
                        ]
                    ),

                    "has_clear_best_tone": (
                        summary[
                            "has_clear_best_tone"
                        ]
                    ),

                    "effective_tone_events": ";".join(
                        str(int(event))
                        for event in summary[
                            "effective_tone_events"
                        ]
                    ),

                    "responsive_channels": ";".join(
                        str(int(channel))
                        for channel in summary[
                            "responsive_channels"
                        ]
                    ),
                }
            )


def plot_uprobe_group_noise_similarity(
    summaries,
    mean_correlation,
    ci_low,
    ci_high,
    p_value,
    title=None,
):
    """
    Plot UPROBE noise-versus-mean-tone depth-profile correlations.

    Visual encoding
    ---------------
    X position:
        cortical recording location

    Left/right grouping:
        Monkey 1 versus Monkey 2

    Marker fill:
        filled = clearly separated maximum-response tone
        open   = no clearly separated maximum-response tone
    """
    from matplotlib.lines import Line2D

    if not summaries:
        raise ValueError(
            "summaries must not be empty"
        )

    correlations = np.asarray(
        [
            summary["noise_mean_tone_correlation"]
            for summary in summaries
        ],
        dtype=float,
    )

    classifications = np.asarray(
        [
            summary["has_clear_best_tone"]
            for summary in summaries
        ],
        dtype=bool,
    )

    session_ids = [
        summary["session_id"]
        for summary in summaries
    ]

    monkeys = [
        monkey_from_session(session_id)
        for session_id in session_ids
    ]

    n_total = len(summaries)
    n_clear = int(np.sum(classifications))
    n_no_clear = n_total - n_clear

    x = np.arange(n_total)

    location_labels = [
        f"Location {index + 1}"
        for index in range(n_total)
    ]

    fig, ax = plt.subplots(
        figsize=(7.4, 5.0),
        constrained_layout=True,
    )

    point_color = "0.35"

    # ---------------------------------------------------------
    # Group mean and bootstrap interval
    # ---------------------------------------------------------
    ax.axhspan(
        ci_low,
        ci_high,
        color="0.93",
        alpha=0.75,
        linewidth=0,
        zorder=0,
    )

    ax.axhline(
        mean_correlation,
        color="0.25",
        linewidth=1.6,
        zorder=1,
    )

    # ---------------------------------------------------------
    # Penetration-level observations
    # ---------------------------------------------------------
    for index, (
        correlation,
        has_clear,
    ) in enumerate(
        zip(
            correlations,
            classifications,
        )
    ):
        ax.scatter(
            index,
            correlation,
            s=88,
            marker="o",
            facecolor=(
                point_color
                if has_clear
                else "white"
            ),
            edgecolor=point_color,
            linewidth=1.6,
            zorder=3,
        )

    # ---------------------------------------------------------
    # Find and mark animal boundary
    # ---------------------------------------------------------
    monkey_change_indices = [
        index
        for index in range(1, n_total)
        if monkeys[index] != monkeys[index - 1]
    ]

    for change_index in monkey_change_indices:
        ax.axvline(
            change_index - 0.5,
            color="0.85",
            linewidth=1.0,
            zorder=0,
        )

    # ---------------------------------------------------------
    # Animal labels above location groups
    # ---------------------------------------------------------
    unique_monkeys = []

    for monkey in monkeys:
        if monkey not in unique_monkeys:
            unique_monkeys.append(monkey)

    for monkey in unique_monkeys:
        indices = [
            index
            for index, value in enumerate(monkeys)
            if value == monkey
        ]

        if not indices:
            continue

        group_center = float(
            np.mean(indices)
        )

        ax.text(
            group_center,
            0.9,
            monkey,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    # ---------------------------------------------------------
    # Axis formatting
    # ---------------------------------------------------------
    ax.set_xticks(x)

    ax.set_xticklabels(
        location_labels,
        rotation=45,
        ha="right",
    )

    ax.set_ylabel(
        "Noise–mean-tone depth-profile correlation (r)"
    )

    ax.set_xlabel(
        "UPROBE recording location"
    )

    ax.set_ylim(
        0.0,
        1.15,
    )

    ax.set_xlim(
        -0.35,
        n_total - 0.65,
    )

    if title is None:
        title = (
            "UPROBE noise–tone depth-profile similarity"
        )

    ax.set_title(
        title,
        fontsize=14,
        pad=34,
    )

    ax.text(
        0.5,
        1.01,
        (
            f"Mean r = {mean_correlation:.3f}, "
            f"bootstrap 95% CI [{ci_low:.3f}, {ci_high:.3f}], "
            f"exact sign-flip p = {p_value:.3f}"
        ),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
    )

    # ---------------------------------------------------------
    # Classification legend only
    # ---------------------------------------------------------
    classification_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=point_color,
            markeredgecolor=point_color,
            markersize=7,
            label=(
                "Clearly separated maximum "
                f"({n_clear}/{n_total})"
            ),
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor=point_color,
            markeredgewidth=1.5,
            markersize=7,
            label=(
                "No clearly separated maximum "
                f"({n_no_clear}/{n_total})"
            ),
        ),
    ]

    ax.legend(
        handles=classification_handles,
        title="Tone-response classification",
        frameon=False,
        loc="lower right",
        fontsize=8.5,
        title_fontsize=9,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return fig, ax


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate UPROBE noise-versus-tone "
            "depth-profile similarity results."
        )
    )

    parser.add_argument(
        "summaries",
        nargs="+",
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs_uprobe/noise_similarity_group"
        ),
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
    )

    args = parser.parse_args()

    summaries = [
        load_summary(path)
        for path in args.summaries
    ]

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    correlations = np.asarray(
        [
            summary[
                "noise_mean_tone_correlation"
            ]
            for summary in summaries
        ],
        dtype=float,
    )

    mean_correlation = float(
        np.nanmean(
            correlations
        )
    )

    median_correlation = float(
        np.nanmedian(
            correlations
        )
    )

    ci_low, ci_high = bootstrap_mean_ci(
        correlations
    )

    p_value = exact_sign_flip_pvalue(
        correlations
    )

    classifications = np.asarray(
        [
            summary[
                "has_clear_best_tone"
            ]
            for summary in summaries
        ],
        dtype=bool,
    )

    margins = np.asarray(
        [
            summary[
                "top_two_relative_margin"
            ]
            for summary in summaries
        ],
        dtype=float,
    )

    n_clear = int(
        np.sum(
            classifications
        )
    )

    n_total = len(
        summaries
    )

    print(
        "\nUPROBE group noise-profile analysis"
    )

    for summary in summaries:
        print(
            f"  {summary['session_id']}: "
            f"noise–mean-tone r = "
            f"{summary['noise_mean_tone_correlation']:.4f}, "
            f"maximum event = "
            f"{summary['numerical_best_tone_event']}, "
            f"top-two margin = "
            f"{100 * summary['top_two_relative_margin']:.1f}%, "
            f"clear maximum = "
            f"{'yes' if summary['has_clear_best_tone'] else 'no'}"
        )

    print(
        "\nGroup depth-profile similarity"
    )

    print(
        f"  Mean correlation: "
        f"{mean_correlation:.4f}"
    )

    print(
        f"  Median correlation: "
        f"{median_correlation:.4f}"
    )

    print(
        f"  Bootstrap 95% CI: "
        f"[{ci_low:.4f}, {ci_high:.4f}]"
    )

    print(
        f"  Exact sign-flip p-value: "
        f"{p_value:.6f}"
    )

    print(
        "\nMaximum-response classification"
    )

    print(
        f"  Clearly separated maximum: "
        f"{n_clear}/{n_total}"
    )

    print(
        f"  No clearly separated maximum: "
        f"{n_total - n_clear}/{n_total}"
    )

    print(
        f"  Mean top-two margin: "
        f"{100 * np.nanmean(margins):.1f}%"
    )

    save_session_csv(
        summaries,
        args.output_dir
        / "uprobe_noise_similarity_session_results.csv",
    )

    np.savez(
        args.output_dir
        / "uprobe_noise_similarity_group_summary.npz",

        session_ids=np.asarray(
            [
                summary[
                    "session_id"
                ]
                for summary in summaries
            ]
        ),

        monkey_labels=np.asarray(
            [
                monkey_from_session(
                    summary[
                        "session_id"
                    ]
                )
                for summary in summaries
            ]
        ),

        noise_mean_tone_correlations=correlations,

        mean_correlation=mean_correlation,

        median_correlation=median_correlation,

        bootstrap_ci=np.asarray(
            [
                ci_low,
                ci_high,
            ],
            dtype=float,
        ),

        exact_sign_flip_pvalue=p_value,

        has_clear_best_tone=classifications,

        top_two_relative_margins=margins,

        numerical_best_tone_events=np.asarray(
            [
                summary[
                    "numerical_best_tone_event"
                ]
                for summary in summaries
            ],
            dtype=int,
        ),

        effective_tone_events=np.asarray(
            [
                summary[
                    "effective_tone_events"
                ]
                for summary in summaries
            ],
            dtype=object,
        ),
    )

    fig, _ax = plot_uprobe_group_noise_similarity(
        summaries=summaries,
        mean_correlation=mean_correlation,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
    )

    fig.savefig(
        args.output_dir
        / "uprobe_group_noise_similarity.png",
        dpi=args.dpi,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"\nSaved group outputs to: "
        f"{args.output_dir}"
    )


if __name__ == "__main__":
    main()
