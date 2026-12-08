"""
figure5.py

Create the complete Figure 5 from previously generated DISC and UPROBE
noise-similarity summary files.

Figure structure

A. Representative DISC spatial maps
B. Representative DISC noise-tone analyses
C. DISC group noise-versus-mean-tone spatial similarity

D. Representative UPROBE depth profiles
E. Representative UPROBE noise-tone analyses
F. UPROBE group noise-versus-mean-tone depth-profile similarity
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

from a1_config import stimulus_name


# =========================================================
# CONFIG
# =========================================================

DISC_ROOT = Path("outputs_disc")
UPROBE_ROOT = Path("outputs_uprobe")

OUTPUT_PATH = Path("figure_5_experimental_geometry.png")

DPI = 600

DISC_CLEAR_SESSION = "sd33_240110_115023"
DISC_AMBIG_SESSION = "cr34_251203_113736"

UPROBE_CLEAR_SESSION = "cr15008"
UPROBE_AMBIG_SESSION = "cr08008"


# =========================================================
# FILE DISCOVERY
# =========================================================

def find_one(root: Path, pattern: str) -> Path:
    """Return exactly one matching file."""

    matches = sorted(root.glob(pattern))

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No files matched:\n"
            f"  root={root}\n"
            f"  pattern={pattern}"
        )

    if len(matches) > 1:
        print(
            f"WARNING: multiple matches for {pattern}; "
            f"using {matches[0]}"
        )

    return matches[0]


def find_disc_summary(session_id: str, use_top_fraction=True) -> Path:
    """Find one DISC per-session summary NPZ."""

    session_dir = DISC_ROOT / session_id

    return find_one(
        session_dir,
        f"mua_noise_tone_similarity_*/"
        f"{session_id}_noise_tone_similarity_summary.npz",
    )


def find_uprobe_summary(session_id: str) -> Path:
    """Find one UPROBE noise-similarity summary."""

    session_dir = UPROBE_ROOT / session_id

    return find_one(
        session_dir,
        f"**/{session_id}_uprobe_noise_similarity_summary.npz",
    )


# =========================================================
# LOADERS
# =========================================================

def load_npz(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def scalar(data, name, cast=float, default=np.nan):
    if name not in data:
        return default

    return cast(np.asarray(data[name]).item())


# =========================================================
# DISC HELPERS
# =========================================================

def load_disc_session(session_id: str) -> dict:
    path = find_disc_summary(session_id)
    data = load_npz(path)

    return {
        "session_id": session_id,
        "tone_events": np.asarray(data["tone_events"], dtype=int),
        "tone_maps": np.asarray(data["tone_maps"], dtype=float),
        "noise_map": np.asarray(data["noise_map"], dtype=float),
        "mean_tone_map": np.asarray(data["mean_tone_map"], dtype=float),
        "noise_tone_correlations": np.asarray(
            data["noise_tone_correlations"],
            dtype=float,
        ),
        "noise_mean_tone_correlation": scalar(
            data,
            "noise_mean_tone_correlation",
        ),
        "tone_response_scores": np.asarray(
            data["tone_response_scores"],
            dtype=float,
        ),
        "numerical_best_tone_event": scalar(
            data,
            "numerical_best_tone_event",
            int,
        ),
        "numerical_best_tone_index": scalar(
            data,
            "numerical_best_tone_index",
            int,
        ),
        "top_two_relative_margin": scalar(
            data,
            "top_two_relative_margin",
        ),
        "has_clear_best_tone": scalar(
            data,
            "has_clear_best_tone",
            bool,
        ),
        "effective_tone_events": np.asarray(
            data["effective_tone_events"],
            dtype=int,
        ),
    }


def plot_disc_map_pair(ax_left, ax_right, session):
    """Plot selected tone map versus noise map."""

    best_index = int(session["numerical_best_tone_index"])
    best_event = int(session["numerical_best_tone_event"])

    tone_map = np.asarray(
        session["tone_maps"][best_index],
        dtype=float,
    )

    noise_map = np.asarray(
        session["noise_map"],
        dtype=float,
    )

    combined = np.concatenate(
        [
            tone_map.ravel(),
            noise_map.ravel(),
        ]
    )

    vmin = np.nanpercentile(combined, 2)
    vmax = np.nanpercentile(combined, 98)

    im = ax_left.imshow(
        tone_map.reshape(8, 8),
        aspect="auto",
        origin="upper",
        vmin=vmin,
        vmax=vmax,
    )

    ax_right.imshow(
        noise_map.reshape(8, 8),
        aspect="auto",
        origin="upper",
        vmin=vmin,
        vmax=vmax,
    )

    ax_left.set_title(
        f"{stimulus_name(best_event)} Hz",
        fontsize=18,
        pad=4,
    )

    ax_right.set_title(
        "Noise",
        fontsize=18,
        pad=4,
    )

    ax_left.set_ylabel(
        "Depth",
        fontsize=18,
    )

    for ax in (ax_left, ax_right):
        ax.set_xticks([])
        ax.set_yticks([])

    return im


def plot_disc_example_analysis(
    ax_corr,
    ax_score,
    session,
    title,
):
    """Plot DISC noise-tone correlations and response scores."""

    events = session["tone_events"]
    correlations = session["noise_tone_correlations"]
    scores = session["tone_response_scores"]

    x = np.arange(len(events))

    effective = np.isin(
        events,
        session["effective_tone_events"],
    )

    ax_corr.plot(
        x,
        correlations,
        marker="o",
        markersize=5,
        linewidth=1.5,
    )

    ax_corr.axhline(
        session["noise_mean_tone_correlation"],
        linestyle="--",
        linewidth=1.2,
    )

    ax_corr.axhline(
        0,
        linestyle=":",
        linewidth=1.0,
    )

    ax_corr.set_ylim(-0.05, 1.05)

    ax_corr.set_ylabel(
        "Noise–tone\ncorrelation",
        fontsize=18,
    )

    ax_corr.set_title(
        title,
        fontsize=18,
        fontweight="bold",
        pad=6,
    )

    ax_corr.tick_params(
        labelbottom=False,
        labelsize=14,
    )

    ax_score.plot(
        x,
        scores,
        marker="o",
        markersize=5,
        linewidth=1.5,
    )

    if np.any(effective):
        ax_score.scatter(
            x[effective],
            scores[effective],
            marker="s",
            s=42,
            zorder=4,
        )

    ax_score.set_ylabel(
        "Mean \nΔMUA",
        fontsize=18,
    )

    ax_score.set_xticks(x)

    ax_score.set_xticklabels(
        [
            str(stimulus_name(int(event)))
            for event in events
        ],
        rotation=45,
        ha="right",
        fontsize=16,
    )

    ax_score.set_xlabel(
        "Tone frequency (Hz)",
        fontsize=18,
    )

    ax_score.tick_params(
        axis="y",
        labelsize=16,
    )


# =========================================================
# UPROBE HELPERS
# =========================================================

def load_uprobe_session(session_id: str) -> dict:
    path = find_uprobe_summary(session_id)
    data = load_npz(path)

    tone_events = (
        np.asarray(
            data["effective_tone_events"],
            dtype=int,
        )
        if "tone_events" not in data
        else np.asarray(
            data["tone_events"],
            dtype=int,
        )
    )

    return {
        "session_id": session_id,
        "tone_events": tone_events,
        "tone_maps": np.asarray(
            data["tone_maps"],
            dtype=float,
        ),
        "noise_map": np.asarray(
            data["noise_map"],
            dtype=float,
        ),
        "mean_tone_profile": np.asarray(
            data["mean_tone_profile"],
            dtype=float,
        ),
        "raw_noise_tone_correlations": np.asarray(
            data["raw_noise_tone_correlations"],
            dtype=float,
        ),
        "noise_mean_tone_correlation": scalar(
            data,
            "noise_mean_tone_correlation",
        ),
        "tone_response_scores": np.asarray(
            data["tone_response_scores"],
            dtype=float,
        ),
        "numerical_best_tone_event": scalar(
            data,
            "numerical_best_tone_event",
            int,
        ),
        "numerical_best_tone_index": scalar(
            data,
            "numerical_best_tone_index",
            int,
        ),
        "top_two_relative_margin": scalar(
            data,
            "top_two_relative_margin",
        ),
        "has_clear_best_tone": scalar(
            data,
            "has_clear_best_tone",
            bool,
        ),
        "effective_tone_events": np.asarray(
            data["effective_tone_events"],
            dtype=int,
        ),
    }


def plot_uprobe_profile_image(ax, session, show_xlabel=True):
    """Plot tone + noise event x depth UPROBE MUA energy."""

    tone_maps = np.asarray(
        session["tone_maps"],
        dtype=float,
    )

    noise_map = np.asarray(
        session["noise_map"],
        dtype=float,
    ).squeeze()

    events = session["tone_events"]

    # -------------------------------------------------
    # Add broadband noise as the final stimulus
    #
    # tone_maps shape: (n_tones, n_depths)
    # noise_map shape: (n_depths,)
    # -------------------------------------------------

    all_maps = np.vstack(
        [
            tone_maps,
            noise_map[np.newaxis, :],
        ]
    )

    ax.imshow(
        all_maps.T,
        aspect="auto",
        origin="upper",
    )

    ax.set_ylabel(
        "UPROBE contact\nby depth",
        fontsize=18,
    )

    if show_xlabel:
        ax.set_xlabel(
            "Stimulus",
            fontsize=18,
        )
    else:
        ax.set_xlabel("")

    ax.set_xticks(
        np.arange(all_maps.shape[0])
    )

    ax.set_xticklabels(
        [
            *[
                str(stimulus_name(int(event)))
                for event in events
            ],
            "Noise",
        ],
        rotation=45,
        ha="right",
        fontsize=14,
    )

    ax.set_yticks([])


def plot_uprobe_example_analysis(
    ax_corr,
    ax_score,
    session,
    title,
):
    """Plot UPROBE noise-tone correlations and response scores."""

    events = session["tone_events"]
    correlations = session["raw_noise_tone_correlations"]
    scores = session["tone_response_scores"]

    x = np.arange(len(events))

    effective = np.isin(
        events,
        session["effective_tone_events"],
    )

    ax_corr.plot(
        x,
        correlations,
        marker="o",
        markersize=5,
        linewidth=1.5,
    )

    ax_corr.axhline(
        session["noise_mean_tone_correlation"],
        linestyle="--",
        linewidth=1.2,
    )

    ax_corr.axhline(
        0,
        linestyle=":",
        linewidth=1.0,
    )

    ax_corr.set_ylim(-0.05, 1.05)

    ax_corr.set_ylabel(
        "Pearson\ncorrelation",
        fontsize=18,
    )

    ax_corr.set_title(
        title,
        fontsize=18,
        fontweight="bold",
        pad=6,
    )

    ax_corr.tick_params(
        labelbottom=False,
        labelsize=14,
    )

    ax_score.plot(
        x,
        scores,
        marker="o",
        markersize=5,
        linewidth=1.5,
    )

    if np.any(effective):
        ax_score.scatter(
            x[effective],
            scores[effective],
            marker="s",
            s=42,
            zorder=4,
        )

    ax_score.set_ylabel(
        "ΔMUA",
        fontsize=18,
    )

    ax_score.set_xticks(x)

    ax_score.set_xticklabels(
        [
            str(stimulus_name(int(event)))
            for event in events
        ],
        rotation=45,
        ha="right",
        fontsize=16,
    )

    ax_score.set_xlabel(
        "Tone frequency (Hz)",
        fontsize=18,
    )

    ax_score.tick_params(
        axis="y",
        labelsize=16,
    )


# =========================================================
# GROUP SUMMARIES
# =========================================================

def disc_group_sessions():
    return [
        "cr19_251103_134626",
        "cr23_251112_122643",
        "cr25_251117_114700",
        "cr34_251203_113736",
        "sd29_230921_145256",
        "sd33_240110_115023",
    ]


def monkey_from_session(session_id):
    if session_id.lower().startswith("cr"):
        return "Monkey 1"

    if session_id.lower().startswith("sd"):
        return "Monkey 2"

    return "Unknown"


def bootstrap_mean_ci(
    values,
    confidence=0.95,
    n_boot=10000,
    seed=0,
):
    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0,
        len(values),
        size=(n_boot, len(values)),
    )

    means = np.mean(
        values[indices],
        axis=1,
    )

    alpha = 1.0 - confidence

    return np.quantile(
        means,
        [
            alpha / 2,
            1 - alpha / 2,
        ],
    )


def exact_sign_flip_pvalue(correlations):
    """Exact sign-flip test on Fisher-z transformed correlations."""

    correlations = np.asarray(
        correlations,
        dtype=float,
    )

    correlations = correlations[
        np.isfinite(correlations)
    ]

    z = np.arctanh(
        np.clip(
            correlations,
            -0.999999,
            0.999999,
        )
    )

    observed = abs(
        np.mean(z)
    )

    n = len(z)

    extreme = 0

    for bits in range(1 << n):
        signs = np.asarray(
            [
                1 if bits & (1 << i) else -1
                for i in range(n)
            ]
        )

        statistic = abs(
            np.mean(z * signs)
        )

        if statistic >= observed - 1e-12:
            extreme += 1

    return extreme / (1 << n)


def get_disc_group_statistics():
    """Return DISC group values and summary statistics."""

    sessions = [
        load_disc_session(session_id)
        for session_id in disc_group_sessions()
    ]

    values = np.asarray(
        [
            session["noise_mean_tone_correlation"]
            for session in sessions
        ],
        dtype=float,
    )

    classifications = np.asarray(
        [
            session["has_clear_best_tone"]
            for session in sessions
        ],
        dtype=bool,
    )

    monkeys = [
        monkey_from_session(
            session["session_id"]
        )
        for session in sessions
    ]

    mean_r = float(
        np.mean(values)
    )

    ci_low, ci_high = bootstrap_mean_ci(
        values
    )

    p_value = exact_sign_flip_pvalue(
        values
    )

    return (
        values,
        classifications,
        monkeys,
        mean_r,
        ci_low,
        ci_high,
        p_value,
    )


def plot_disc_group(
    ax,
    values,
    classifications,
    monkeys,
    mean_r,
    ci_low,
    ci_high,
):
    """Plot DISC group summary."""

    x = np.arange(
        len(values)
    )

    for index, (value, clear) in enumerate(
        zip(values, classifications)
    ):
        ax.scatter(
            index,
            value,
            s=105,
            marker="o",
            facecolor="0.35" if clear else "white",
            edgecolor="0.35",
            linewidth=1.8,
            zorder=3,
        )

    for index in range(
        1,
        len(monkeys),
    ):
        if monkeys[index] != monkeys[index - 1]:
            ax.axvline(
                index - 0.5,
                linewidth=1.2,
                color="0.85",
                zorder=0,
            )

    ax.axhspan(
        ci_low,
        ci_high,
        alpha=0.25,
        color="0.7",
        linewidth=0,
        zorder=0,
    )

    ax.axhline(
        mean_r,
        linewidth=1.7,
        color="0.35",
        zorder=1,
    )

    ax.set_ylim(
        0,
        1.05,
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [
            f"Location {i + 1}"
            for i in range(len(values))
        ],
        rotation=45,
        ha="right",
        fontsize=16,
    )

    ax.set_xlabel(
        "DISC recording location",
        fontsize=18,
    )

    ax.set_ylabel(
        "Noise–mean-tone\nspatial correlation (r)",
        fontsize=18,
    )

    ax.tick_params(
        axis="y",
        labelsize=16,
    )

    n_clear = int(
        np.sum(classifications)
    )

    n_total = len(
        classifications
    )

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="0.35",
            markeredgecolor="0.35",
            markersize=8,
            label=(
                f"Clearly separated maximum "
                f"({n_clear}/{n_total})"
            ),
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="0.35",
            markersize=8,
            label=(
                f"No clearly separated maximum "
                f"({n_total - n_clear}/{n_total})"
            ),
        ),
    ]

    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=18,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def get_uprobe_group_statistics():
    """Return UPROBE group values and summary statistics."""

    group_path = (
        UPROBE_ROOT
        / "noise_similarity_group"
        / "uprobe_noise_similarity_group_summary.npz"
    )

    if not group_path.exists():
        raise FileNotFoundError(
            f"UPROBE group summary not found: "
            f"{group_path}"
        )

    data = np.load(
        group_path,
        allow_pickle=True,
    )

    values = np.asarray(
        data["noise_mean_tone_correlations"],
        dtype=float,
    )

    classifications = np.asarray(
        data["has_clear_best_tone"],
        dtype=bool,
    )

    mean_r = float(
        np.asarray(
            data["mean_correlation"]
        ).item()
    )

    ci = np.asarray(
        data["bootstrap_ci"],
        dtype=float,
    )

    p_value = float(
        np.asarray(
            data["exact_sign_flip_pvalue"]
        ).item()
    )

    monkey_labels = np.asarray(
        [
            "Monkey 1" if index < 4 else "Monkey 2"
            for index in range(len(values))
        ]
    )

    return (
        values,
        classifications,
        monkey_labels,
        mean_r,
        ci,
        p_value,
    )


def plot_uprobe_group(
    ax,
    values,
    classifications,
    monkey_labels,
    mean_r,
    ci,
):
    """Plot UPROBE group summary."""

    x = np.arange(
        len(values)
    )

    for index, (value, clear) in enumerate(
        zip(values, classifications)
    ):
        ax.scatter(
            index,
            value,
            s=105,
            marker="o",
            facecolor="0.35" if clear else "white",
            edgecolor="0.35",
            linewidth=1.8,
            zorder=3,
        )

    for index in range(
        1,
        len(values),
    ):
        if (
            monkey_labels[index]
            != monkey_labels[index - 1]
        ):
            ax.axvline(
                index - 0.5,
                color="0.85",
                linewidth=1.2,
                zorder=0,
            )

    ax.axhspan(
        ci[0],
        ci[1],
        color="0.90",
        alpha=0.75,
        linewidth=0,
        zorder=0,
    )

    ax.axhline(
        mean_r,
        color="0.35",
        linewidth=1.7,
        zorder=1,
    )

    ax.set_ylim(
        0,
        1.05,
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [
            f"Location {index + 1}"
            for index in range(len(values))
        ],
        rotation=45,
        ha="right",
        fontsize=16,
    )

    ax.set_xlabel(
        "UPROBE recording location",
        fontsize=18,
    )

    ax.set_ylabel(
        "Noise–mean-tone\n"
        "depth-profile correlation (r)",
        fontsize=18,
    )

    ax.tick_params(
        axis="y",
        labelsize=16,
    )

    n_clear = int(
        np.sum(classifications)
    )

    n_total = len(
        classifications
    )

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="0.35",
            markeredgecolor="0.35",
            markersize=8,
            label=(
                f"Clearly separated maximum "
                f"({n_clear}/{n_total})"
            ),
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="0.35",
            markersize=8,
            label=(
                f"No clearly separated maximum "
                f"({n_total - n_clear}/{n_total})"
            ),
        ),
    ]

    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=18,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# =========================================================
# TEXT / HEADING HELPERS
# =========================================================

def add_heading_axis(
    fig,
    subplot_spec,
    label,
    title,
):
    """
    Add a centered main panel heading.

    The complete heading is treated as one text object so that
    Matplotlib centers the entire heading over the panel.
    """

    ax = fig.add_subplot(
        subplot_spec
    )

    ax.axis("off")

    ax.text(
        0.5,
        0.5,
        f"{label}. {title}",
        transform=ax.transAxes,
        fontsize=20,
        fontweight="bold",
        ha="center",
        va="center",
    )

    return ax


def add_centered_text_axis(
    fig,
    subplot_spec,
    text,
    fontsize=18,
    fontweight="normal",
    y=0.5,
):
    """Create an invisible row containing centered text."""

    ax = fig.add_subplot(subplot_spec)
    ax.axis("off")

    ax.text(
        0.5,
        y,
        text,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight=fontweight,
        ha="center",
        va="center",
    )

    return ax

# =========================================================
# MAIN FIGURE
# =========================================================

def main():
    plt.rcParams.update(
        {
            "font.family": "Arial",

            # General text
            "font.size": 18,

            # Axes
            "axes.titlesize": 20,
            "axes.labelsize": 16,

            # Ticks
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,

            # Legend
            "legend.fontsize": 14,

            # Line / tick appearance
            "axes.linewidth": 1.2,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.major.size": 5,
            "ytick.major.size": 5,

            # Editable vector fonts
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # -----------------------------------------------------
    # Load representative sessions
    # -----------------------------------------------------

    disc_clear = load_disc_session(
        DISC_CLEAR_SESSION
    )

    disc_ambig = load_disc_session(
        DISC_AMBIG_SESSION
    )

    uprobe_clear = load_uprobe_session(
        UPROBE_CLEAR_SESSION
    )

    uprobe_ambig = load_uprobe_session(
        UPROBE_AMBIG_SESSION
    )

    # -----------------------------------------------------
    # Load group summaries once
    # -----------------------------------------------------

    (
        disc_values,
        disc_classifications,
        disc_monkeys,
        disc_mean_r,
        disc_ci_low,
        disc_ci_high,
        disc_p,
    ) = get_disc_group_statistics()

    (
        uprobe_values,
        uprobe_classifications,
        uprobe_monkeys,
        uprobe_mean_r,
        uprobe_ci,
        uprobe_p,
    ) = get_uprobe_group_statistics()

    # -----------------------------------------------------
    # Figure
    # -----------------------------------------------------

    fig = plt.figure(
        figsize=(21, 14),
        constrained_layout=False,
    )

    outer = fig.add_gridspec(
        2,
        3,

        width_ratios=[
            1.32,
            1.18,
            0.98,
        ],

        height_ratios=[
            1,
            1,
        ],

        left=0.055,
        right=0.985,
        top=0.975,
        bottom=0.105,

        # Horizontal separation between A/B/C and D/E/F
        wspace=0.22,

        # IMPORTANT:
        # Reduced from 0.27.
        # This removes the excessive blank strip between rows.
        hspace=0.23,
    )

    # =====================================================
    # A — DISC maps
    # =====================================================

    panel_a = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=outer[0, 0],

        height_ratios=[
            0.11,
            0.89,
        ],

        hspace=0.03,
    )

    add_heading_axis(
        fig,
        panel_a[0, 0],
        "A",
        "Example DISC MUA spatial maps",
    )

    # We explicitly give each example its own title row.
    # This prevents titles from colliding with heatmap titles.
    gs_a = GridSpecFromSubplotSpec(
        6,
        2,
        subplot_spec=panel_a[1, 0],

        height_ratios=[
            0.45,  # Example 1 heading
            1.00,  # Example 1 images
            0.14,  # DISC columns
            0.45,  # Example 2 heading
            1.00,  # Example 2 images
            0.14,  # DISC columns
        ],

        wspace=0.08,
        hspace=0.18,
    )

    # Example 1 heading
    add_centered_text_axis(
        fig,
        gs_a[0, :],
        "Example 1 (clearly separated maximum)",
        fontsize=18,
        fontweight="bold",
    )

    ax_a11 = fig.add_subplot(
        gs_a[1, 0]
    )

    ax_a12 = fig.add_subplot(
        gs_a[1, 1]
    )

    plot_disc_map_pair(
        ax_a11,
        ax_a12,
        disc_clear,
    )

    add_centered_text_axis(
        fig,
        gs_a[2, :],
        "DISC columns",
        fontsize=18,
    )

    # Example 2 heading
    add_centered_text_axis(
        fig,
        gs_a[3, :],
        "Example 2 (no clearly separated maximum)",
        fontsize=18,
        fontweight="bold",
    )

    ax_a21 = fig.add_subplot(
        gs_a[4, 0]
    )

    ax_a22 = fig.add_subplot(
        gs_a[4, 1]
    )

    plot_disc_map_pair(
        ax_a21,
        ax_a22,
        disc_ambig,
    )

    add_centered_text_axis(
        fig,
        gs_a[5, :],
        "DISC columns",
        fontsize=18,
    )

    # =====================================================
    # B — DISC example analyses
    # =====================================================

    panel_b = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=outer[0, 1],

        height_ratios=[
            0.11,
            0.89,
        ],

        hspace=0.03,
    )

    add_heading_axis(
        fig,
        panel_b[0, 0],
        "B",
        "Analysis of example DISC MUA maps",
    )

    # Two separate example blocks.
    # hspace here controls separation BETWEEN examples.
    gs_b_examples = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=panel_b[1, 0],

        height_ratios=[
            1,
            1,
        ],

        # More separation than previous version.
        hspace=0.75,
    )

    # Example 1
    gs_b1 = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=gs_b_examples[0, 0],

        height_ratios=[
            1,
            1,
        ],

        # Small separation WITHIN the example.
        hspace=0.50,
    )

    ax_b1 = fig.add_subplot(
        gs_b1[0, 0]
    )

    ax_b2 = fig.add_subplot(
        gs_b1[1, 0]
    )

    plot_disc_example_analysis(
        ax_b1,
        ax_b2,
        disc_clear,
        "DISC example 1",
    )

    # Example 2
    gs_b2 = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=gs_b_examples[1, 0],

        height_ratios=[
            1,
            1,
        ],

        hspace=0.50,
    )

    ax_b3 = fig.add_subplot(
        gs_b2[0, 0]
    )

    ax_b4 = fig.add_subplot(
        gs_b2[1, 0]
    )

    plot_disc_example_analysis(
        ax_b3,
        ax_b4,
        disc_ambig,
        "DISC example 2",
    )

    # =====================================================
    # C — DISC group
    # =====================================================

    # C uses:
    # 1. Main heading
    # 2. Statistics row
    # 3. Plot
    #
    # This prevents any title collision.

    panel_c = GridSpecFromSubplotSpec(
        3,
        1,
        subplot_spec=outer[0, 2],

        height_ratios=[
            0.11,
            0.08,
            0.81,
        ],

        hspace=0.02,
    )

    add_heading_axis(
        fig,
        panel_c[0, 0],
        "C",
        "DISC group summary",
    )

    add_centered_text_axis(
        fig,
        panel_c[1, 0],
        (
            f"Mean r = {disc_mean_r:.3f}, "
            f"95% CI [{disc_ci_low:.3f}, "
            f"{disc_ci_high:.3f}], "
            f"p = {disc_p:.3f}"
        ),
        fontsize=18,
    )

    ax_c = fig.add_subplot(
        panel_c[2, 0]
    )

    plot_disc_group(
        ax_c,
        disc_values,
        disc_classifications,
        disc_monkeys,
        disc_mean_r,
        disc_ci_low,
        disc_ci_high,
    )

    # =====================================================
    # D — UPROBE profiles
    # =====================================================

    panel_d = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=outer[1, 0],

        height_ratios=[
            0.11,
            0.89,
        ],

        hspace=0.03,
    )

    add_heading_axis(
        fig,
        panel_d[0, 0],
        "D",
        "Example UPROBE MUA frequency-depth maps",
    )

    # Give the example titles their own rows, exactly as in A.
    gs_d = GridSpecFromSubplotSpec(
        4,
        1,
        subplot_spec=panel_d[1, 0],

        height_ratios=[
            0.11,
            1.0,
            0.60,
            1.0,
        ],

        hspace=0.12,
    )

    add_centered_text_axis(
        fig,
        gs_d[0, 0],
        "Example 1 (clearly separated maximum)",
        fontsize=18,
        fontweight="bold",
    )

    ax_d1 = fig.add_subplot(
        gs_d[1, 0]
    )

    plot_uprobe_profile_image(
        ax_d1,
        uprobe_clear,
    )

    add_centered_text_axis(
        fig,
        gs_d[2, 0],
        "Example 2 (no clearly separated maximum)",
        fontsize=18,
        fontweight="bold",
        y=0.05
    )

    ax_d2 = fig.add_subplot(
        gs_d[3, 0]
    )

    plot_uprobe_profile_image(
        ax_d2,
        uprobe_ambig,
        show_xlabel=True,
    )

    # =====================================================
    # E — UPROBE example analyses
    # =====================================================

    panel_e = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=outer[1, 1],

        height_ratios=[
            0.11,
            0.89,
        ],

        hspace=0.03,
    )

    add_heading_axis(
        fig,
        panel_e[0, 0],
        "E",
        "Example UPROBE MUA frequency-depth maps",
    )

    gs_e_examples = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=panel_e[1, 0],

        height_ratios=[
            1,
            1,
        ],

        # Same increased between-example spacing as B.
        hspace=0.75,
    )

    # Example 1
    gs_e1 = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=gs_e_examples[0, 0],

        height_ratios=[
            1,
            1,
        ],

        hspace=0.12,
    )

    ax_e1 = fig.add_subplot(
        gs_e1[0, 0]
    )

    ax_e2 = fig.add_subplot(
        gs_e1[1, 0]
    )

    plot_uprobe_example_analysis(
        ax_e1,
        ax_e2,
        uprobe_clear,
        "UPROBE example 1",
    )

    # Example 2
    gs_e2 = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=gs_e_examples[1, 0],

        height_ratios=[
            1,
            1,
        ],

        hspace=0.12,
    )

    ax_e3 = fig.add_subplot(
        gs_e2[0, 0]
    )

    ax_e4 = fig.add_subplot(
        gs_e2[1, 0]
    )

    plot_uprobe_example_analysis(
        ax_e3,
        ax_e4,
        uprobe_ambig,
        "UPROBE example 2",
    )

    # =====================================================
    # F — UPROBE group
    # =====================================================

    # IMPORTANT:
    # Main heading, monkey-count row, statistics row,
    # and plot are all physically separate.
    #
    # No title can overlap another.

    panel_f = GridSpecFromSubplotSpec(
        4,
        1,
        subplot_spec=outer[1, 2],

        height_ratios=[
            0.11,
            0.055,
            0.055,
            0.78,
        ],

        hspace=0.01,
    )

    add_heading_axis(
        fig,
        panel_f[0, 0],
        "F",
        "UPROBE group summary",
    )

    add_centered_text_axis(
        fig,
        panel_f[1, 0],
        "Monkey 1: n=4, Monkey 2: n=4",
        fontsize=18,
    )

    add_centered_text_axis(
        fig,
        panel_f[2, 0],
        (
            f"Mean r = {uprobe_mean_r:.3f}, "
            f"95% CI [{uprobe_ci[0]:.3f}, "
            f"{uprobe_ci[1]:.3f}], "
            f"p = {uprobe_p:.3f}"
        ),
        fontsize=18,
    )

    ax_f = fig.add_subplot(
        panel_f[3, 0]
    )

    plot_uprobe_group(
        ax_f,
        uprobe_values,
        uprobe_classifications,
        uprobe_monkeys,
        uprobe_mean_r,
        uprobe_ci,
    )

    # =====================================================
    # EXPORT
    # =====================================================

    fig.savefig(
        OUTPUT_PATH,
        dpi=DPI,
    )

    fig.savefig(
        OUTPUT_PATH.with_suffix(".pdf"),
    )

    plt.close(fig)

    print(
        f"Saved Figure 5 to:\n"
        f"  {OUTPUT_PATH}\n"
        f"  {OUTPUT_PATH.with_suffix('.pdf')}"
    )


if __name__ == "__main__":
    main()