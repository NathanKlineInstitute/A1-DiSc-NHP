from typing import Dict, List, Tuple, Optional

import numpy as np

from a1_config import ProcessingConfig
from a1_utils import warn_large

def rank_problematic_contacts(
    energy_summary,
    eps=1e-9,
    top_n=10,
):
    mean_energy = energy_summary["mean_energy"]
    std_energy = energy_summary["std_energy"]

    mean_over_events = np.nanmean(mean_energy, axis=0)
    std_over_events = np.nanmean(std_energy, axis=0)

    reliability = np.abs(mean_over_events) / (std_over_events + eps)

    rows = []

    for ch in range(mean_energy.shape[1]):
        rows.append({
            "channel": ch,
            "column": ch // 8 + 1,
            "row": ch % 8,
            "mean_energy": mean_over_events[ch],
            "std_energy": std_over_events[ch],
            "reliability": reliability[ch],
        })

    rows = sorted(rows, key=lambda r: r["reliability"])

    print("\nLowest-reliability contacts:")
    for r in rows[:top_n]:
        print(
            f"ch {r['channel']:02d} | "
            f"col {r['column']} row {r['row']} | "
            f"mean={r['mean_energy']:.4f}, "
            f"std={r['std_energy']:.4f}, "
            f"reliability={r['reliability']:.4f}"
        )

    return rows

def compute_contact_energy_by_event(
    windows,
    event_values,
    window_time_ms,
    response_window=(0, 50),
    baseline_window=(-10, 0),
    metric="mean_abs",
    energy_mode="delta",  # "delta" or "response"
):
    windows = np.asarray(windows, dtype=float)
    event_values = np.asarray(event_values).reshape(-1)
    window_time_ms = np.asarray(window_time_ms)

    if windows.ndim != 3:
        raise ValueError("windows must have shape trials x time x channels")

    if windows.shape[0] != event_values.size:
        raise ValueError("event_values must match number of trials")

    if windows.shape[1] != window_time_ms.size:
        raise ValueError("window_time_ms must match time dimension")

    if metric not in {"mean_abs", "rms", "power"}:
        raise ValueError("metric must be one of: 'mean_abs', 'rms', 'power'")

    if energy_mode not in {"delta", "response"}:
        raise ValueError("energy_mode must be either 'delta' or 'response'")

    events = np.sort(np.unique(event_values))

    resp_mask = (
        (window_time_ms >= response_window[0])
        & (window_time_ms <= response_window[1])
    )

    base_mask = (
        (window_time_ms >= baseline_window[0])
        & (window_time_ms <= baseline_window[1])
    )

    if not np.any(resp_mask):
        raise ValueError(f"No samples found in response_window={response_window}")

    if energy_mode == "delta" and not np.any(base_mask):
        raise ValueError(f"No samples found in baseline_window={baseline_window}")

    n_channels = windows.shape[2]

    mean_energy = np.full((len(events), n_channels), np.nan)
    std_energy = np.full((len(events), n_channels), np.nan)
    sem_energy = np.full((len(events), n_channels), np.nan)
    n_trials_valid = np.full((len(events), n_channels), 0, dtype=int)

    for e_idx, event_value in enumerate(events):
        trial_data = windows[event_values == event_value]

        if metric == "mean_abs":
            resp = np.nanmean(np.abs(trial_data[:, resp_mask, :]), axis=1)

            if energy_mode == "delta":
                base = np.nanmean(np.abs(trial_data[:, base_mask, :]), axis=1)
                energy = resp - base
            else:
                energy = resp

        elif metric == "rms":
            resp = np.sqrt(
                np.nanmean(trial_data[:, resp_mask, :] ** 2, axis=1)
            )

            if energy_mode == "delta":
                base = np.sqrt(
                    np.nanmean(trial_data[:, base_mask, :] ** 2, axis=1)
                )
                energy = resp - base
            else:
                energy = resp

        elif metric == "power":
            resp = np.nanmean(trial_data[:, resp_mask, :] ** 2, axis=1)

            if energy_mode == "delta":
                base = np.nanmean(trial_data[:, base_mask, :] ** 2, axis=1)
                energy = resp - base
            else:
                energy = resp

        mean_energy[e_idx] = np.nanmean(energy, axis=0)
        std_energy[e_idx] = np.nanstd(energy, axis=0, ddof=1)

        n_trials = np.sum(~np.isnan(energy), axis=0)
        n_trials_valid[e_idx] = n_trials

        sem = std_energy[e_idx] / np.sqrt(n_trials)
        sem[n_trials < 2] = np.nan
        sem_energy[e_idx] = sem

    return {
        "events": events,
        "mean_energy": mean_energy,
        "std_energy": std_energy,
        "sem_energy": sem_energy,
        "n_trials": n_trials_valid,
        "response_window": response_window,
        "baseline_window": baseline_window if energy_mode == "delta" else None,
        "metric": metric,
        "energy_mode": energy_mode,
    }

def compute_column_csd_from_lfp(lfp_time_by_depth: np.ndarray) -> np.ndarray:
    """
    Compute unscaled second spatial derivative along an 8-channel column.

    Input shape: (time, depth_channel)
    Output shape: same; boundary rows are NaN.
    """
    lfp_time_by_depth = np.asarray(lfp_time_by_depth, dtype=float)
    csd = np.full(lfp_time_by_depth.shape, np.nan, dtype=float)

    if lfp_time_by_depth.ndim == 2 and lfp_time_by_depth.shape[1] >= 3:
        csd[:, 1:-1] = -(
            lfp_time_by_depth[:, :-2]
            - 2.0 * lfp_time_by_depth[:, 1:-1]
            + lfp_time_by_depth[:, 2:]
        )

    return csd


def channel_groups_by_column(config: ProcessingConfig) -> List[np.ndarray]:
    return [
        np.arange(
            col * config.channels_per_column,
            (col + 1) * config.channels_per_column,
            dtype=int,
        )
        for col in range(config.n_columns)
    ]


def compute_lfp_csd_by_event(
    lfp_windows: np.ndarray,
    event_values: np.ndarray,
    window_time_ms: np.ndarray,
    config: ProcessingConfig = ProcessingConfig(),
) -> Dict[int, Dict]:
    lfp_windows = np.asarray(lfp_windows, dtype=float)
    event_values = np.asarray(event_values, dtype=int).reshape(-1)
    window_time_ms = np.asarray(window_time_ms, dtype=float).reshape(-1)

    if lfp_windows.ndim != 3:
        raise ValueError(
            "Expected lfp_windows with shape (event, time, channel); got {}.".format(
                lfp_windows.shape
            )
        )

    if lfp_windows.shape[2] != config.expected_channels:
        raise ValueError(
            "Expected {} channels for DISC CSD, got {}.".format(
                config.expected_channels,
                lfp_windows.shape[2],
            )
        )

    aligned_count = min(lfp_windows.shape[0], event_values.size)
    if lfp_windows.shape[0] != event_values.size:
        warn_large(
            "LFP window count ({}) and event count ({}) differ; using first {}.".format(
                lfp_windows.shape[0],
                event_values.size,
                aligned_count,
            )
        )

    lfp_windows = lfp_windows[:aligned_count]
    event_values = event_values[:aligned_count]
    groups = channel_groups_by_column(config)

    records_by_event = {}

    for event_value in np.unique(event_values):
        event_value = int(event_value)
        mask = event_values == event_value
        event_windows = lfp_windows[mask]

        if event_windows.size == 0:
            continue

        mean_lfp = np.nanmean(event_windows, axis=0)
        lfp_columns = [mean_lfp[:, group] for group in groups]
        csd_columns = [
            compute_column_csd_from_lfp(col_lfp)
            for col_lfp in lfp_columns
        ]

        records_by_event[event_value] = {
            "event_value": event_value,
            "n_windows": int(event_windows.shape[0]),
            "mean_lfp": mean_lfp,
            "lfp_columns": lfp_columns,
            "csd_columns": csd_columns,
            "channel_groups": groups,
            "window_time_ms": window_time_ms,
        }

    return records_by_event

def compute_csd_windows_from_lfp_windows(
    lfp_windows,
    config=ProcessingConfig(),
):
    lfp_windows = np.asarray(lfp_windows, dtype=float)

    if lfp_windows.ndim != 3:
        raise ValueError("lfp_windows must have shape trials x time x channels")

    if lfp_windows.shape[2] != config.expected_channels:
        raise ValueError(
            f"Expected {config.expected_channels} channels, got {lfp_windows.shape[2]}"
        )

    groups = channel_groups_by_column(config)

    n_trials, n_time, n_channels = lfp_windows.shape
    csd_windows = np.full_like(lfp_windows, np.nan, dtype=float)

    for trial_idx in range(n_trials):
        trial_lfp = lfp_windows[trial_idx]  # time x channels

        for group in groups:
            col_lfp = trial_lfp[:, group]  # time x rows
            col_csd = compute_column_csd_from_lfp(col_lfp)

            if col_csd.shape != col_lfp.shape:
                raise ValueError(
                    "compute_column_csd_from_lfp must return same shape as input. "
                    f"Got {col_csd.shape}, expected {col_lfp.shape}"
                )

            # Important: avoid advanced indexing axis swap
            csd_windows[trial_idx][:, group] = col_csd

    return csd_windows

def mean_by_event(
    windows: np.ndarray,
    event_values: np.ndarray,
) -> Dict[int, np.ndarray]:
    windows = np.asarray(windows, dtype=float)
    event_values = np.asarray(event_values, dtype=int).reshape(-1)

    aligned_count = min(windows.shape[0], event_values.size)
    windows = windows[:aligned_count]
    event_values = event_values[:aligned_count]

    return {
        int(ev): np.nanmean(windows[event_values == ev], axis=0)
        for ev in np.unique(event_values)
    }


def peak_latency_ms(
    mean_trace: np.ndarray,
    time_ms: np.ndarray,
    search_window_ms: Tuple[float, float] = (0.0, 100.0),
    mode: str = "abs",
) -> float:
    mean_trace = np.asarray(mean_trace, dtype=float).reshape(-1)
    time_ms = np.asarray(time_ms, dtype=float).reshape(-1)

    mask = (time_ms >= search_window_ms[0]) & (time_ms <= search_window_ms[1])

    if not np.any(mask):
        return np.nan

    values = mean_trace[mask]
    local_time = time_ms[mask]

    if mode == "max":
        idx = int(np.nanargmax(values))
    elif mode == "min":
        idx = int(np.nanargmin(values))
    elif mode == "abs":
        idx = int(np.nanargmax(np.abs(values)))
    else:
        raise ValueError("mode must be 'max', 'min', or 'abs'.")

    return float(local_time[idx])


def summarize_event_counts(events: np.ndarray) -> Dict[int, int]:
    unique, counts = np.unique(events, return_counts=True)

    return {
        int(ev): int(count)
        for ev, count in zip(unique, counts)
    }


def compute_trial_amplitude_distribution(
    windows: np.ndarray,
    event_values: np.ndarray,
    window_time_ms: np.ndarray,
    event_value: int,
    target_time_ms: float,
    average_window_ms: float = 5.0,
    channel: Optional[int] = None,
    metric: str = "mean_abs",
    amplitude_mode: str = "response",  # "response" or "delta"
    baseline_window_ms: Tuple[float, float] = (-50, -10),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute one average signal-amplitude value per trial for a given event type
    and time window.

    amplitude_mode
    --------------
    "response":
        trial_value = metric(response_window)

    "delta":
        trial_value = metric(response_window) - metric(baseline_window)
    """

    windows = np.asarray(windows, dtype=float)
    event_values = np.asarray(event_values).reshape(-1)
    window_time_ms = np.asarray(window_time_ms, dtype=float).reshape(-1)

    if windows.ndim != 3:
        raise ValueError("windows must have shape trials x time x channels")

    aligned_count = min(windows.shape[0], event_values.size)
    windows = windows[:aligned_count]
    event_values = event_values[:aligned_count]

    if windows.shape[1] != window_time_ms.size:
        raise ValueError("window_time_ms must match time dimension")

    if metric not in {"mean", "mean_abs", "rms", "peak_abs"}:
        raise ValueError(
            "metric must be one of: 'mean', 'mean_abs', 'rms', 'peak_abs'"
        )

    if amplitude_mode not in {"response", "delta"}:
        raise ValueError("amplitude_mode must be either 'response' or 'delta'")

    event_mask = event_values == event_value
    selected_trial_indices = np.flatnonzero(event_mask)

    if not np.any(event_mask):
        raise ValueError(f"No trials found for event value {event_value}.")

    response_mask = (
        np.abs(window_time_ms - target_time_ms)
        <= average_window_ms / 2.0
    )

    baseline_mask = (
        (window_time_ms >= baseline_window_ms[0])
        & (window_time_ms <= baseline_window_ms[1])
    )

    if not np.any(response_mask):
        raise ValueError(f"No time samples found around {target_time_ms} ms.")

    if amplitude_mode == "delta" and not np.any(baseline_mask):
        raise ValueError(
            f"No samples found in baseline_window_ms={baseline_window_ms}"
        )

    response_selected = windows[event_mask][:, response_mask, :]

    if channel is not None:
        response_selected = response_selected[:, :, channel]
        reduce_axes = 1
    else:
        reduce_axes = (1, 2)

    def summarize(x):
        if metric == "mean":
            return np.nanmean(x, axis=reduce_axes)

        if metric == "mean_abs":
            return np.nanmean(np.abs(x), axis=reduce_axes)

        if metric == "rms":
            return np.sqrt(np.nanmean(x ** 2, axis=reduce_axes))

        if metric == "peak_abs":
            return np.nanmax(np.abs(x), axis=reduce_axes)

        raise ValueError(f"Unknown metric: {metric}")

    response_values = summarize(response_selected)

    if amplitude_mode == "response":
        trial_values = response_values

    else:  # amplitude_mode == "delta"
        baseline_selected = windows[event_mask][:, baseline_mask, :]

        if channel is not None:
            baseline_selected = baseline_selected[:, :, channel]

        baseline_values = summarize(baseline_selected)
        trial_values = response_values - baseline_values

    return trial_values, selected_trial_indices

def compute_trial_amplitude_statistics(
    windows: np.ndarray,
    event_values: np.ndarray,
    window_time_ms: np.ndarray,
    event_value: int,
    target_time_ms: float,
    average_window_ms: float = 5.0,
    channel: Optional[int] = None,
    metric: str = "mean_abs",
    amplitude_mode: str = "response",
    baseline_window_ms: Tuple[float, float] = (-50, -10),
    outlier_factor: float = 1.5,
    trim_fraction: float = 0.10,
) -> Dict:
    """Compute trial-amplitude values and robustness/outlier statistics."""

    trial_values, selected_trial_indices = compute_trial_amplitude_distribution(
        windows=windows,
        event_values=event_values,
        window_time_ms=window_time_ms,
        event_value=event_value,
        target_time_ms=target_time_ms,
        average_window_ms=average_window_ms,
        channel=channel,
        metric=metric,
        amplitude_mode=amplitude_mode,
        baseline_window_ms=baseline_window_ms,
    )

    trial_values = np.asarray(trial_values, dtype=float)

    finite_mask = np.isfinite(trial_values)
    finite_values = trial_values[finite_mask]

    if finite_values.size == 0:
        raise ValueError("No finite trial amplitude values found.")

    mean_value = np.nanmean(finite_values)
    median_value = np.nanmedian(finite_values)
    std_value = np.nanstd(finite_values)

    q1 = np.nanpercentile(finite_values, 25)
    q3 = np.nanpercentile(finite_values, 75)
    iqr = q3 - q1

    high_threshold = q3 + outlier_factor * iqr
    high_mask = finite_mask & (trial_values > high_threshold)

    n_trials = int(finite_values.size)
    n_high = int(np.sum(high_mask))
    high_trial_fraction = n_high / n_trials if n_trials else np.nan

    total_energy = np.nansum(np.abs(finite_values))
    high_energy = np.nansum(np.abs(trial_values[high_mask]))

    high_energy_fraction = (
        high_energy / total_energy
        if total_energy > 0
        else np.nan
    )

    sorted_values = np.sort(finite_values)
    n_trim = int(np.floor(trim_fraction * sorted_values.size))

    if n_trim > 0 and sorted_values.size > 2 * n_trim:
        trimmed_values = sorted_values[n_trim:-n_trim]
    else:
        trimmed_values = sorted_values

    trimmed_mean = np.nanmean(trimmed_values)

    return {
        "trial_values": trial_values,
        "selected_trial_indices": selected_trial_indices,
        "finite_mask": finite_mask,
        "mean": mean_value,
        "median": median_value,
        "std": std_value,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "high_threshold": high_threshold,
        "high_mask": high_mask,
        "n_trials": n_trials,
        "n_high": n_high,
        "high_trial_fraction": high_trial_fraction,
        "high_energy_fraction": high_energy_fraction,
        "high_amplitude_fraction": high_energy_fraction,  # backward-compatible alias
        "trimmed_mean": trimmed_mean,
        "trim_fraction": trim_fraction,
        "outlier_factor": outlier_factor,
    }

# FOR UPROBE

def compute_uprobe_lfp_by_event(
    lfp_windows: np.ndarray,
    event_values: np.ndarray,
    window_time_ms: np.ndarray,
) -> Dict[int, Dict]:
    """
    Compute event-wise mean LFP responses for Uprobe recordings.

    Uprobe structure
    ----------------
    lfp_windows shape:
        (event, time, channel)

    channels:
        23 neural channels, ordered linearly as stored in @e.cnt.

    Unlike DISC, this does not compute CSD because Uprobe does not have
    the same 8x8 column geometry.
    """

    lfp_windows = np.asarray(lfp_windows, dtype=float)
    event_values = np.asarray(event_values, dtype=int).reshape(-1)
    window_time_ms = np.asarray(window_time_ms, dtype=float).reshape(-1)

    if lfp_windows.ndim != 3:
        raise ValueError(
            "Expected lfp_windows with shape (event, time, channel); got {}.".format(
                lfp_windows.shape
            )
        )

    aligned_count = min(lfp_windows.shape[0], event_values.size)

    if lfp_windows.shape[0] != event_values.size:
        warn_large(
            "LFP window count ({}) and event count ({}) differ; using first {}.".format(
                lfp_windows.shape[0],
                event_values.size,
                aligned_count,
            )
        )

    lfp_windows = lfp_windows[:aligned_count]
    event_values = event_values[:aligned_count]

    records_by_event = {}

    for event_value in np.unique(event_values):
        event_value = int(event_value)
        mask = event_values == event_value
        event_windows = lfp_windows[mask]

        if event_windows.size == 0:
            continue

        mean_lfp = np.nanmean(event_windows, axis=0)

        records_by_event[event_value] = {
            "event_value": event_value,
            "n_windows": int(event_windows.shape[0]),
            "mean_lfp": mean_lfp,
            "channel_mean": np.nanmean(mean_lfp, axis=0),
            "time_mean": np.nanmean(mean_lfp, axis=1),
            "window_time_ms": window_time_ms,
            "channel_indices": np.arange(mean_lfp.shape[1]),
        }

    return records_by_event

def compute_uprobe_csd_windows_from_lfp_windows(
    lfp_windows,
    channel_indices=None,
):
    """
    Compute trial-level CSD for a linear UPROBE.

    Input:
        lfp_windows: trials x time x channels

    Output:
        csd_windows: trials x time x selected_channels
    """
    lfp_windows = np.asarray(lfp_windows, dtype=float)

    if lfp_windows.ndim != 3:
        raise ValueError("lfp_windows must be trials x time x channels")

    if channel_indices is None:
        # UPROBE signal channels are usually first 23 channels: 0–22
        channel_indices = np.arange(23)

    channel_indices = np.asarray(channel_indices, dtype=int)

    lfp_sel = lfp_windows[:, :, channel_indices]

    # second spatial derivative along probe depth axis
    csd_windows = np.full_like(lfp_sel, np.nan)

    # CSD ≈ -d²V/dz²
    csd_windows[:, :, 1:-1] = -(
        lfp_sel[:, :, :-2]
        - 2 * lfp_sel[:, :, 1:-1]
        + lfp_sel[:, :, 2:]
    )

    return csd_windows

def summarize_uprobe_channels(data, sampling_rate_hz=2000.0):
    data = np.asarray(data, dtype=float)

    rows = []
    for ch in range(data.shape[1]):
        x = data[:, ch]

        rows.append({
            "channel": ch,
            "mean": np.nanmean(x),
            "std": np.nanstd(x),
            "min": np.nanmin(x),
            "max": np.nanmax(x),
            "ptp": np.nanmax(x) - np.nanmin(x),
            "n_above_100": int(np.sum(x > 100)),
            "frac_above_100": float(np.mean(x > 100)),
        })

    return rows
# -----------------------------------------------------------------------------
# DISC noise-versus-tone spatial similarity
# -----------------------------------------------------------------------------

def _pairwise_finite_vectors(x, y):
    """Return paired finite values from two one-dimensional arrays."""
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)

    if x.size != y.size:
        raise ValueError("x and y must contain the same number of values")

    valid = np.isfinite(x) & np.isfinite(y)
    return x[valid], y[valid]


def _pearson_correlation(x, y):
    """Compute Pearson r without requiring SciPy."""
    x, y = _pairwise_finite_vectors(x, y)

    if x.size < 3:
        return np.nan

    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)
    denominator = np.sqrt(
        np.sum(x_centered ** 2) * np.sum(y_centered ** 2)
    )

    if not np.isfinite(denominator) or denominator <= 0:
        return np.nan

    return float(np.sum(x_centered * y_centered) / denominator)


def _rank_average_ties(values):
    """Return one-based average ranks, including tied values."""
    values = np.asarray(values, dtype=float).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=float)

    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and sorted_values[stop] == sorted_values[start]:
            stop += 1

        average_rank = 0.5 * ((start + 1) + stop)
        ranks[order[start:stop]] = average_rank
        start = stop

    return ranks


def _spearman_correlation(x, y):
    """Compute Spearman rank correlation without requiring SciPy."""
    x, y = _pairwise_finite_vectors(x, y)

    if x.size < 3:
        return np.nan

    return _pearson_correlation(
        _rank_average_ties(x),
        _rank_average_ties(y),
    )


def compute_noise_tone_spatial_similarity(
    energy_summary,
    noise_event=15,
    tone_events=None,
    quantity="mean_energy",
    correlation="pearson",
    best_tone_score="top_fraction_mean",
    best_tone_top_fraction=0.25,
    clear_best_min_margin=0.20,
    effective_tone_fraction=0.90,
):
    """
    Compare the DISC event-15 noise map with tone-evoked spatial maps.

    Tone-response strength is determined independently of the noise map.
    The numerical maximum is classified as a clear best tone only when its
    response score exceeds the second-highest score by the requested relative
    margin.

    Parameters
    ----------
    energy_summary : dict
        Output from compute_contact_energy_by_event().

    noise_event : int, default=15
        Broadband-noise event code.

    tone_events : sequence of int, optional
        Tone events. Defaults to every event except noise_event.

    quantity : str, default="mean_energy"
        Event-by-contact array used as the spatial maps.

    correlation : {"pearson", "spearman"}
        Spatial correlation across DISC contacts.

    best_tone_score : {
        "mean", "sum_positive", "top_fraction_mean", "percentile"
    }
        Rule used to calculate tone-response strength independently of noise.

    best_tone_top_fraction : float, default=0.25
        Fraction of strongest contacts included in top_fraction_mean.

    clear_best_min_margin : float, default=0.20
        Required relative difference between the largest and second-largest
        tone-response scores:

            (largest - second_largest) / abs(largest)

    effective_tone_fraction : float, default=0.90
        Tones at or above this fraction of the numerical maximum are classified
        as similarly effective.

    Returns
    -------
    dict
        Tone maps, noise correlations, response scores, numerical and
        second-highest tones, clear-best classification, and paired
        best-versus-other correlation measurements.
    """
    events = np.asarray(
        energy_summary["events"],
        dtype=int,
    ).reshape(-1)

    maps = np.asarray(
        energy_summary[quantity],
        dtype=float,
    )

    if maps.ndim != 2:
        raise ValueError(
            f"{quantity} must have shape events x contacts"
        )

    if maps.shape[0] != events.size:
        raise ValueError(
            "Number of maps must match number of events"
        )

    if not 0.0 < best_tone_top_fraction <= 1.0:
        raise ValueError(
            "best_tone_top_fraction must be in (0, 1]"
        )

    if not 0.0 <= clear_best_min_margin < 1.0:
        raise ValueError(
            "clear_best_min_margin must be in [0, 1)"
        )

    if not 0.0 < effective_tone_fraction <= 1.0:
        raise ValueError(
            "effective_tone_fraction must be in (0, 1]"
        )

    noise_indices = np.flatnonzero(
        events == int(noise_event)
    )

    if noise_indices.size != 1:
        raise ValueError(
            f"Expected exactly one event-{noise_event} row, "
            f"found {noise_indices.size}"
        )

    if tone_events is None:
        tone_events = events[
            events != int(noise_event)
        ]
    else:
        tone_events = np.asarray(
            tone_events,
            dtype=int,
        ).reshape(-1)

    if int(noise_event) in set(tone_events.tolist()):
        raise ValueError(
            "tone_events must not include noise_event"
        )

    missing = sorted(
        set(tone_events.tolist())
        - set(events.tolist())
    )

    if missing:
        raise ValueError(
            f"Tone events absent from energy summary: {missing}"
        )

    if correlation == "pearson":
        corr_fn = _pearson_correlation
    elif correlation == "spearman":
        corr_fn = _spearman_correlation
    else:
        raise ValueError(
            "correlation must be 'pearson' or 'spearman'"
        )

    noise_map = np.asarray(
        maps[noise_indices[0]],
        dtype=float,
    )

    tone_maps = []
    tone_scores = []
    correlations = []

    for event_value in tone_events:
        event_indices = np.flatnonzero(
            events == int(event_value)
        )

        if event_indices.size != 1:
            raise ValueError(
                f"Expected exactly one map for event {event_value}"
            )

        tone_map = np.asarray(
            maps[event_indices[0]],
            dtype=float,
        )

        tone_maps.append(tone_map)

        finite_values = tone_map[
            np.isfinite(tone_map)
        ]

        if finite_values.size == 0:
            score = np.nan

        elif best_tone_score == "mean":
            score = np.nanmean(
                finite_values
            )

        elif best_tone_score == "sum_positive":
            score = np.sum(
                np.clip(
                    finite_values,
                    0.0,
                    None,
                )
            )

        elif best_tone_score == "top_fraction_mean":
            n_top = max(
                1,
                int(np.ceil(
                    best_tone_top_fraction
                    * finite_values.size
                )),
            )

            top_values = np.partition(
                finite_values,
                -n_top,
            )[-n_top:]

            score = np.nanmean(
                top_values
            )

        elif best_tone_score == "percentile":
            percentile = (
                100.0
                * (1.0 - best_tone_top_fraction)
            )

            score = np.nanpercentile(
                finite_values,
                percentile,
            )

        else:
            raise ValueError(
                "best_tone_score must be one of: "
                "'mean', 'sum_positive', "
                "'top_fraction_mean', or 'percentile'"
            )

        tone_scores.append(
            float(score)
        )

        correlations.append(
            corr_fn(
                noise_map,
                tone_map,
            )
        )

    tone_maps = np.asarray(
        tone_maps,
        dtype=float,
    )

    tone_scores = np.asarray(
        tone_scores,
        dtype=float,
    )

    correlations = np.asarray(
        correlations,
        dtype=float,
    )

    # ---------------------------------------------------------
    # Mean tone-evoked DISC spatial map
    # ---------------------------------------------------------
    mean_tone_map = np.nanmean(
        tone_maps,
        axis=0,
    )

    noise_mean_tone_correlation = corr_fn(
        noise_map,
        mean_tone_map,
    )

    finite_score_indices = np.flatnonzero(
        np.isfinite(tone_scores)
    )

    if finite_score_indices.size == 0:
        raise ValueError(
            "No finite tone-response scores were found"
        )

    ranked_indices = finite_score_indices[
        np.argsort(
            tone_scores[finite_score_indices]
        )[::-1]
    ]

    numerical_best_idx = int(
        ranked_indices[0]
    )

    numerical_best_event = int(
        tone_events[numerical_best_idx]
    )

    numerical_best_score = float(
        tone_scores[numerical_best_idx]
    )

    if ranked_indices.size >= 2:
        second_best_idx = int(
            ranked_indices[1]
        )

        second_best_event = int(
            tone_events[second_best_idx]
        )

        second_best_score = float(
            tone_scores[second_best_idx]
        )
    else:
        second_best_idx = -1
        second_best_event = -1
        second_best_score = np.nan

    if (
        np.isfinite(numerical_best_score)
        and numerical_best_score > 0
        and np.isfinite(second_best_score)
    ):
        top_two_relative_margin = (
            numerical_best_score
            - second_best_score
        ) / abs(numerical_best_score)
    else:
        top_two_relative_margin = np.nan

    has_clear_best_tone = bool(
        np.isfinite(top_two_relative_margin)
        and top_two_relative_margin
        >= clear_best_min_margin
    )

    if numerical_best_score > 0:
        effective_threshold = (
            effective_tone_fraction
            * numerical_best_score
        )

        effective_mask = (
            tone_scores
            >= effective_threshold
        )
    else:
        effective_threshold = np.nan

        effective_mask = np.zeros(
            tone_events.size,
            dtype=bool,
        )

    effective_tone_events = tone_events[
        effective_mask
    ]

    effective_tone_scores = tone_scores[
        effective_mask
    ]

    numerical_best_correlation = float(
        correlations[numerical_best_idx]
    )

    other_mask = (
        np.arange(tone_events.size)
        != numerical_best_idx
    )

    other_correlations = correlations[
        other_mask
    ]

    finite_other = other_correlations[
        np.isfinite(other_correlations)
    ]

    mean_other = (
        float(np.mean(finite_other))
        if finite_other.size
        else np.nan
    )

    median_other = (
        float(np.median(finite_other))
        if finite_other.size
        else np.nan
    )

    return {
        "noise_event": int(noise_event),
        "tone_events": np.asarray(
            tone_events,
            dtype=int,
        ),
        "tone_maps": tone_maps,
        "noise_map": noise_map,
        "mean_tone_map": mean_tone_map,

        "noise_mean_tone_correlation": float(
            noise_mean_tone_correlation
        ),
        "tone_response_scores": tone_scores,
        "noise_tone_correlations": correlations,
        "correlation_method": correlation,
        "best_tone_score_method": best_tone_score,
        "best_tone_top_fraction": float(
            best_tone_top_fraction
        ),

        # Revised classification
        "numerical_best_tone_index": (
            numerical_best_idx
        ),
        "numerical_best_tone_event": (
            numerical_best_event
        ),
        "numerical_best_tone_score": (
            numerical_best_score
        ),
        "numerical_best_tone_map": (
            tone_maps[numerical_best_idx]
        ),
        "numerical_best_tone_correlation": (
            numerical_best_correlation
        ),
        "second_best_tone_index": (
            second_best_idx
        ),
        "second_best_tone_event": (
            second_best_event
        ),
        "second_best_tone_score": (
            second_best_score
        ),
        "top_two_relative_margin": float(
            top_two_relative_margin
        ),
        "clear_best_min_margin": float(
            clear_best_min_margin
        ),
        "has_clear_best_tone": (
            has_clear_best_tone
        ),
        "effective_tone_fraction": float(
            effective_tone_fraction
        ),
        "effective_tone_threshold": float(
            effective_threshold
        ),
        "effective_tone_events": np.asarray(
            effective_tone_events,
            dtype=int,
        ),
        "effective_tone_scores": np.asarray(
            effective_tone_scores,
            dtype=float,
        ),

        # Paired group comparison
        "other_tone_correlations": (
            other_correlations
        ),
        "mean_other_tone_correlation": (
            mean_other
        ),
        "median_other_tone_correlation": (
            median_other
        ),
        "numerical_best_minus_mean_other": (
            numerical_best_correlation
            - mean_other
        ),
        "numerical_best_minus_median_other": (
            numerical_best_correlation
            - median_other
        ),

        # Backward-compatible aliases
        "best_tone_index": numerical_best_idx,
        "best_tone_event": numerical_best_event,
        "best_tone_map": tone_maps[
            numerical_best_idx
        ],
        "best_tone_response_score": (
            numerical_best_score
        ),
        "best_tone_correlation": (
            numerical_best_correlation
        ),
        "best_minus_mean_other": (
            numerical_best_correlation
            - mean_other
        ),
        "best_minus_median_other": (
            numerical_best_correlation
            - median_other
        ),
        "quantity": quantity,
    }


def strongest_contiguous_finite_window(
    values,
    finite_indices,
    window_size,
):
    """
    Select the contiguous channel window with the largest summed response.

    Windows containing non-finite values are excluded.
    """
    values = np.asarray(
        values,
        dtype=float,
    ).reshape(-1)

    finite_indices = np.asarray(
        finite_indices,
        dtype=int,
    ).reshape(-1)

    if window_size < 1:
        raise ValueError(
            "window_size must be at least 1"
        )

    if window_size > values.size:
        raise ValueError(
            "window_size cannot exceed the number of channels"
        )

    finite_mask = np.zeros(
        values.size,
        dtype=bool,
    )

    finite_mask[finite_indices] = True

    window_scores = np.full(
        values.size - window_size + 1,
        np.nan,
    )

    for start in range(
        values.size - window_size + 1
    ):
        stop = start + window_size
        window_mask = finite_mask[start:stop]

        if np.all(window_mask):
            window_scores[start] = np.nansum(
                values[start:stop]
            )

    if not np.any(
        np.isfinite(window_scores)
    ):
        raise ValueError(
            "No fully finite contiguous responsive window found"
        )

    best_start = int(
        np.nanargmax(window_scores)
    )

    return np.arange(
        best_start,
        best_start + window_size,
        dtype=int,
    )


def compute_uprobe_noise_tone_similarity(
    energy_summary,
    noise_event=15,
    tone_events=None,
    responsive_fraction=0.40,
    correlation="pearson",
    clear_best_min_margin=0.20,
    effective_tone_fraction=0.90,
):
    """
    Compare event-15 noise with tone-evoked UPROBE depth profiles.

    The primary result is the correlation between the noise depth profile and
    the mean tone-evoked depth profile.

    The function also calculates tone-response strength within an independently
    defined responsive depth region. A tone is called a clear best tone only
    when its score exceeds the second-highest score by a specified relative
    margin.

    Parameters
    ----------
    energy_summary : dict
        Output from compute_event_channel_energy(). Required keys:
        events, channels, energy.

    noise_event : int, default=15
        Broadband-noise event code.

    tone_events : sequence of int, optional
        Tone events. By default, all events other than noise_event.

    responsive_fraction : float, default=0.40
        Fraction of UPROBE channels used as the responsive depth region.
        Channels are selected from the mean tone profile only.

    correlation : {"pearson", "spearman"}
        Correlation across UPROBE channels.

    clear_best_min_margin : float, default=0.20
        Minimum relative difference between the largest and second-largest
        tone scores required to call the maximum a clear best tone.

        margin = (largest - second_largest) / abs(largest)

    effective_tone_fraction : float, default=0.90
        Tones with scores at least this fraction of the maximum are classified
        as similarly effective tones.

    Returns
    -------
    dict
        Noise-versus-mean-tone correlation, per-tone correlations, tone
        response scores, responsive channels, and best-tone clarity measures.
    """
    events = np.asarray(
        energy_summary["events"],
        dtype=int,
    ).reshape(-1)

    channels = np.asarray(
        energy_summary["channels"],
        dtype=int,
    ).reshape(-1)

    energy = np.asarray(
        energy_summary["energy"],
        dtype=float,
    )

    if energy.ndim != 2:
        raise ValueError(
            "energy must have shape events x channels"
        )

    if energy.shape != (events.size, channels.size):
        raise ValueError(
            "energy shape does not match events and channels"
        )

    if not 0.0 < responsive_fraction <= 1.0:
        raise ValueError(
            "responsive_fraction must be in (0, 1]"
        )

    if not 0.0 <= clear_best_min_margin < 1.0:
        raise ValueError(
            "clear_best_min_margin must be in [0, 1)"
        )

    if not 0.0 < effective_tone_fraction <= 1.0:
        raise ValueError(
            "effective_tone_fraction must be in (0, 1]"
        )

    noise_indices = np.flatnonzero(
        events == int(noise_event)
    )

    if noise_indices.size != 1:
        raise ValueError(
            f"Expected exactly one event-{noise_event} row, "
            f"found {noise_indices.size}"
        )

    if tone_events is None:
        tone_events = events[
            events != int(noise_event)
        ]
    else:
        tone_events = np.asarray(
            tone_events,
            dtype=int,
        ).reshape(-1)

    if int(noise_event) in set(tone_events.tolist()):
        raise ValueError(
            "tone_events must not include noise_event"
        )

    missing = sorted(
        set(tone_events.tolist())
        - set(events.tolist())
    )

    if missing:
        raise ValueError(
            f"Tone events absent from energy summary: {missing}"
        )

    if correlation == "pearson":
        corr_fn = _pearson_correlation
    elif correlation == "spearman":
        corr_fn = _spearman_correlation
    else:
        raise ValueError(
            "correlation must be 'pearson' or 'spearman'"
        )

    tone_maps = []

    for event_value in tone_events:
        event_indices = np.flatnonzero(
            events == int(event_value)
        )

        if event_indices.size != 1:
            raise ValueError(
                f"Expected exactly one row for event {event_value}, "
                f"found {event_indices.size}"
            )

        tone_maps.append(
            energy[event_indices[0]]
        )

    tone_maps = np.asarray(
        tone_maps,
        dtype=float,
    )

    noise_map = np.asarray(
        energy[noise_indices[0]],
        dtype=float,
    )

    # ---------------------------------------------------------
    # Primary reference: mean tone-evoked depth profile
    # ---------------------------------------------------------
    mean_tone_profile = np.nanmean(
        tone_maps,
        axis=0,
    )

    noise_mean_tone_correlation = corr_fn(
        noise_map,
        mean_tone_profile,
    )

    raw_noise_tone_correlations = np.asarray(
        [
            corr_fn(noise_map, tone_map)
            for tone_map in tone_maps
        ],
        dtype=float,
    )

    # ---------------------------------------------------------
    # Define responsive depth region from tone data only
    # ---------------------------------------------------------
    finite_indices = np.flatnonzero(
        np.isfinite(mean_tone_profile)
    )

    if finite_indices.size == 0:
        raise ValueError(
            "Mean tone profile contains no finite values"
        )

    n_responsive = max(
        1,
        int(np.ceil(
            responsive_fraction
            * finite_indices.size
        )),
    )

    responsive_indices = strongest_contiguous_finite_window(
        values=mean_tone_profile,
        finite_indices=finite_indices,
        window_size=n_responsive,
    )

    responsive_channels = channels[
        responsive_indices
    ]

    # ---------------------------------------------------------
    # Tone-response scores
    # ---------------------------------------------------------
    # Negative delta values do not contribute positively to the score.
    tone_response_scores = np.nanmean(
        np.clip(
            tone_maps[:, responsive_indices],
            0.0,
            None,
        ),
        axis=1,
    )

    finite_score_indices = np.flatnonzero(
        np.isfinite(tone_response_scores)
    )

    if finite_score_indices.size == 0:
        raise ValueError(
            "No finite tone-response scores were found"
        )

    ranked_indices = finite_score_indices[
        np.argsort(
            tone_response_scores[finite_score_indices]
        )[::-1]
    ]

    numerical_best_idx = int(
        ranked_indices[0]
    )

    numerical_best_event = int(
        tone_events[numerical_best_idx]
    )

    numerical_best_score = float(
        tone_response_scores[numerical_best_idx]
    )

    if ranked_indices.size >= 2:
        second_best_idx = int(
            ranked_indices[1]
        )
        second_best_event = int(
            tone_events[second_best_idx]
        )
        second_best_score = float(
            tone_response_scores[second_best_idx]
        )
    else:
        second_best_idx = -1
        second_best_event = -1
        second_best_score = np.nan

    if (
        np.isfinite(numerical_best_score)
        and numerical_best_score > 0
        and np.isfinite(second_best_score)
    ):
        top_two_relative_margin = (
            numerical_best_score
            - second_best_score
        ) / abs(numerical_best_score)
    else:
        top_two_relative_margin = np.nan

    has_clear_best_tone = bool(
        np.isfinite(top_two_relative_margin)
        and top_two_relative_margin
        >= clear_best_min_margin
    )

    if numerical_best_score > 0:
        effective_threshold = (
            effective_tone_fraction
            * numerical_best_score
        )

        effective_mask = (
            tone_response_scores
            >= effective_threshold
        )
    else:
        effective_threshold = np.nan
        effective_mask = np.zeros(
            tone_events.size,
            dtype=bool,
        )

    effective_tone_events = tone_events[
        effective_mask
    ]

    effective_tone_scores = tone_response_scores[
        effective_mask
    ]

    return {
        "noise_event": int(noise_event),
        "tone_events": np.asarray(
            tone_events,
            dtype=int,
        ),
        "channels": channels,
        "tone_maps": tone_maps,
        "noise_map": noise_map,
        "mean_tone_profile": mean_tone_profile,
        "responsive_indices": responsive_indices,
        "responsive_channels": responsive_channels,
        "responsive_fraction": float(
            responsive_fraction
        ),
        "raw_noise_tone_correlations": (
            raw_noise_tone_correlations
        ),
        "noise_mean_tone_correlation": float(
            noise_mean_tone_correlation
        ),
        "tone_response_scores": tone_response_scores,
        "numerical_best_tone_index": (
            numerical_best_idx
        ),
        "numerical_best_tone_event": (
            numerical_best_event
        ),
        "numerical_best_tone_score": (
            numerical_best_score
        ),
        "second_best_tone_index": (
            second_best_idx
        ),
        "second_best_tone_event": (
            second_best_event
        ),
        "second_best_tone_score": (
            second_best_score
        ),
        "top_two_relative_margin": float(
            top_two_relative_margin
        ),
        "clear_best_min_margin": float(
            clear_best_min_margin
        ),
        "has_clear_best_tone": (
            has_clear_best_tone
        ),
        "effective_tone_fraction": float(
            effective_tone_fraction
        ),
        "effective_tone_threshold": float(
            effective_threshold
        ),
        "effective_tone_events": np.asarray(
            effective_tone_events,
            dtype=int,
        ),
        "effective_tone_scores": np.asarray(
            effective_tone_scores,
            dtype=float,
        ),
        "correlation_method": correlation,
    }