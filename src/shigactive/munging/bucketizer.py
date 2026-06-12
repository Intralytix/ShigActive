from __future__ import annotations

import numpy as np


def bucketize_events(
    *,
    event_times: np.ndarray,
    event_weights: np.ndarray,
    event_dysentery: np.ndarray,
    participant_indices: np.ndarray,
    history_indices: np.ndarray,
    n_histories: int,
    n_participants: int,
    bin_width_hours: float,
    max_study_hours: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Bucketizes continuous events into fixed-width hour bins.
    Input arrays should be 1D, sorted by time if possible (not strictly required).
    Returns 3D arrays of shape (n_histories, n_participants, n_bins) for:
    - loose_count
    - loose_weight
    - dysentery_count
    - max_loose_weight
    """
    n_bins = int(np.ceil(max_study_hours / bin_width_hours))

    loose_count_bins = np.zeros((n_histories, n_participants, n_bins), dtype=int)
    loose_weight_bins = np.zeros((n_histories, n_participants, n_bins), dtype=float)
    dysentery_count_bins = np.zeros((n_histories, n_participants, n_bins), dtype=int)
    max_loose_weight_bins = np.zeros((n_histories, n_participants, n_bins), dtype=float)

    if len(event_times) == 0:
        return (
            loose_count_bins,
            loose_weight_bins,
            dysentery_count_bins,
            max_loose_weight_bins,
        )

    bin_indices = np.floor(event_times / bin_width_hours).astype(int)

    # Filter out events out of bounds
    valid = (bin_indices >= 0) & (bin_indices < n_bins)

    if not np.all(valid):
        bin_indices = bin_indices[valid]
        event_weights = event_weights[valid]
        event_dysentery = event_dysentery[valid]
        participant_indices = participant_indices[valid]
        history_indices = history_indices[valid]

    # We can use np.add.at for accumulation
    np.add.at(loose_count_bins, (history_indices, participant_indices, bin_indices), 1)
    np.add.at(
        loose_weight_bins,
        (history_indices, participant_indices, bin_indices),
        event_weights,
    )
    np.add.at(
        dysentery_count_bins,
        (history_indices, participant_indices, bin_indices),
        event_dysentery,
    )
    np.maximum.at(
        max_loose_weight_bins,
        (history_indices, participant_indices, bin_indices),
        event_weights,
    )

    return (
        loose_count_bins,
        loose_weight_bins,
        dysentery_count_bins,
        max_loose_weight_bins,
    )
