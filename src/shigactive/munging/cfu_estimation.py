from __future__ import annotations

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel

from shigactive.munging.dataset import load_table


def _summarize_draws(draws: np.ndarray, prefix: str) -> pd.DataFrame:
    hdi_75 = az.hdi(draws.T, prob=0.75)
    return pd.DataFrame(
        {
            f"{prefix}_mean": np.mean(draws, axis=0),
            f"{prefix}_sd": np.std(draws, axis=0),
            f"{prefix}_median": np.median(draws, axis=0),
            f"{prefix}_q025": np.quantile(draws, 0.025, axis=0),
            f"{prefix}_q975": np.quantile(draws, 0.975, axis=0),
            f"{prefix}_cr75_low": hdi_75[:, 0],
            f"{prefix}_cr75_high": hdi_75[:, 1],
        }
    )


def _summarize_draws_by_group_id(
    draws: np.ndarray,
    group_ids: np.ndarray,
    prefix: str,
) -> pd.DataFrame:
    summary = _summarize_draws(draws, prefix)
    summary.insert(0, "_group_id", group_ids.astype(int))
    return summary


def _mean_by_group_per_draw(
    draws: np.ndarray, group_index: np.ndarray, n_groups: int
) -> np.ndarray:
    """Aggregate draws by group using per-draw arithmetic mean.

    draws shape: (n_draws, n_items)
    group_index shape: (n_items,), values in [0, n_groups)
    returns shape: (n_draws, n_groups)
    """
    n_draws, n_items = draws.shape
    if n_items != group_index.shape[0]:
        raise ValueError("group_index length must match draws second dimension")

    counts = np.bincount(group_index, minlength=n_groups).astype(float)
    out = np.empty((n_draws, n_groups), dtype=float)

    for d in range(n_draws):
        sums = np.zeros(n_groups, dtype=float)
        np.add.at(sums, group_index, draws[d, :])
        out[d, :] = sums / counts

    return out


def estimate_cfu_burdens(
    *,
    outputs_dir: Path,
    chains: int = 2,
    iter_warmup: int = 500,
    iter_sampling: int = 500,
    parallel_chains: int = 2,
) -> dict[str, pd.DataFrame]:
    """Estimate latent CFU/g burden and derive posterior summaries.

    Returns posterior tables for CFU and PFU:
    - sample: per-stool sample posterior summaries
    - participant_day: per participant/day posterior summaries from full draws
    - group_day: per treatment/day posterior summaries from full draws
    - pfu_sample: per PFU sample posterior summaries
    - pfu_participant_day: per participant/day PFU posterior summaries
    - pfu_group_day: per treatment/day PFU posterior summaries
    """
    from shigactive.analysis.cfu_estimator import CfuEstimatorModel

    model_path = CfuEstimatorModel.posterior_stan_file()
    model = CmdStanModel(stan_file=str(model_path))

    data = CfuEstimatorModel().build_data(outputs_dir=outputs_dir)
    fit = model.sample(
        data=data,
        chains=chains,
        parallel_chains=parallel_chains,
        iter_warmup=iter_warmup,
        iter_sampling=iter_sampling,
        show_progress=False,
        refresh=1,
    )

    # Sample-level draws: shape (n_draws, S)
    # All summaries are computed on log10 CFU/g scale.
    log10_draws = fit.stan_variable("log10_cfu_g")

    pfu_log10_draws = fit.stan_variable("log10_pfu_g")

    return summarize_cfu_draws(
        outputs_dir=outputs_dir,
        log10_draws=log10_draws,
        pfu_log10_draws=pfu_log10_draws,
    )


def summarize_cfu_draws(
    *,
    outputs_dir: Path,
    log10_draws: np.ndarray,
    pfu_log10_draws: np.ndarray,
) -> dict[str, pd.DataFrame]:
    samples = load_table("cfu_samples", outputs_dir=outputs_dir).copy()
    samples = samples.sort_values("sample_index").reset_index(drop=True)
    if "day_raw" not in samples.columns:
        samples["day_raw"] = samples["day"]

    if log10_draws.shape[1] != samples.shape[0]:
        raise ValueError("Mismatch between posterior sample count and cfu_samples rows")

    sample_summary = _summarize_draws(log10_draws, "log10_cfu_g")
    sample_table = pd.concat([samples, sample_summary], axis=1)

    # 1) participant-day posterior from full draws
    pid_day = samples[["pid", "day", "day_raw"]].copy()
    pid_day_keys = pd.MultiIndex.from_arrays([pid_day["pid"], pid_day["day_raw"]])
    pid_day["_group_id"], pid_day_uniques = pd.factorize(pid_day_keys)
    n_pid_day = len(pid_day_uniques)

    pid_day_draws = _mean_by_group_per_draw(
        draws=log10_draws,
        group_index=np.asarray(pid_day["_group_id"], dtype=int),
        n_groups=n_pid_day,
    )

    pid_day_group_ids = np.arange(n_pid_day, dtype=int)

    pid_day_meta = (
        pid_day.assign(_group_id=pid_day["_group_id"].astype(int))
        .groupby("_group_id", as_index=False)
        .agg(
            pid=("pid", "first"),
            day=("day", "first"),
            day_raw=("day_raw", "first"),
            n_samples=("pid", "size"),
        )
        .reset_index(drop=True)
    )

    pid_day_summary = _summarize_draws_by_group_id(
        pid_day_draws,
        pid_day_group_ids,
        "log10_cfu_g",
    )
    participant_day_table = (
        pid_day_meta.merge(pid_day_summary, on="_group_id", how="inner")
        .sort_values(by=["pid", "day_raw"])
        .reset_index(drop=True)
    )

    # 2) treatment-day posterior from full participant-day draws
    participants = load_table("participants", outputs_dir=outputs_dir)
    pid_day_treatment = participant_day_table.merge(
        participants[["pid", "treatment"]],
        on="pid",
        how="left",
    )

    group_day_keys = pd.MultiIndex.from_arrays(
        [pid_day_treatment["treatment"], pid_day_treatment["day_raw"]]
    )
    pid_day_treatment["_group_id"], group_day_uniques = pd.factorize(group_day_keys)
    n_group_day = len(group_day_uniques)

    group_day_draws = _mean_by_group_per_draw(
        draws=pid_day_draws,
        group_index=np.asarray(pid_day_treatment["_group_id"], dtype=int),
        n_groups=n_group_day,
    )

    group_day_group_ids = np.arange(n_group_day, dtype=int)

    group_day_meta = (
        pid_day_treatment.groupby("_group_id", as_index=False)
        .agg(
            treatment=("treatment", "first"),
            day_raw=("day_raw", "first"),
            day=("day", "first"),
            n_participants=("pid", "nunique"),
        )
        .reset_index(drop=True)
    )

    group_day_summary = _summarize_draws_by_group_id(
        group_day_draws,
        group_day_group_ids,
        "log10_cfu_g",
    )
    group_day_table = (
        group_day_meta.merge(group_day_summary, on="_group_id", how="inner")
        .sort_values(by=["treatment", "day_raw"])
        .reset_index(drop=True)
    )

    pfu_plate = load_table("pfu_plate_observations", outputs_dir=outputs_dir).copy()
    if pfu_plate.empty:
        pfu_sample_table = pd.DataFrame()
        pfu_participant_day_table = pd.DataFrame()
        pfu_group_day_table = pd.DataFrame()
    else:
        if "day_raw" not in pfu_plate.columns:
            pfu_plate["day_raw"] = pfu_plate["day"]
        pfu_samples = (
            pfu_plate[["pid", "day", "day_raw"]]
            .drop_duplicates()
            .sort_values(["pid", "day_raw", "day"])
            .reset_index(drop=True)
        )
        pfu_samples["pfu_sample_index"] = np.arange(1, pfu_samples.shape[0] + 1)

        if pfu_log10_draws.shape[1] != pfu_samples.shape[0]:
            raise ValueError(
                "Mismatch between PFU posterior sample count and pfu sample rows"
            )

        pfu_sample_summary = _summarize_draws(pfu_log10_draws, "log10_pfu_g")
        pfu_sample_table = pd.concat([pfu_samples, pfu_sample_summary], axis=1)

        pfu_pid_day = pfu_samples[["pid", "day", "day_raw"]].copy()
        pfu_pid_day_keys = pd.MultiIndex.from_arrays(
            [pfu_pid_day["pid"], pfu_pid_day["day_raw"]]
        )
        pfu_pid_day["_group_id"], pfu_pid_day_uniques = pd.factorize(pfu_pid_day_keys)
        n_pfu_pid_day = len(pfu_pid_day_uniques)

        pfu_pid_day_draws = _mean_by_group_per_draw(
            draws=pfu_log10_draws,
            group_index=np.asarray(pfu_pid_day["_group_id"], dtype=int),
            n_groups=n_pfu_pid_day,
        )

        pfu_pid_day_group_ids = np.arange(n_pfu_pid_day, dtype=int)
        pfu_pid_day_meta = (
            pfu_pid_day.assign(_group_id=pfu_pid_day["_group_id"].astype(int))
            .groupby("_group_id", as_index=False)
            .agg(
                pid=("pid", "first"),
                day=("day", "first"),
                day_raw=("day_raw", "first"),
                n_samples=("pid", "size"),
            )
            .reset_index(drop=True)
        )
        pfu_pid_day_summary = _summarize_draws_by_group_id(
            pfu_pid_day_draws,
            pfu_pid_day_group_ids,
            "log10_pfu_g",
        )
        pfu_participant_day_table = (
            pfu_pid_day_meta.merge(pfu_pid_day_summary, on="_group_id", how="inner")
            .sort_values(by=["pid", "day_raw"])
            .reset_index(drop=True)
        )

        pfu_pid_day_treatment = pfu_participant_day_table.merge(
            participants[["pid", "treatment"]],
            on="pid",
            how="left",
        )
        pfu_group_day_keys = pd.MultiIndex.from_arrays(
            [pfu_pid_day_treatment["treatment"], pfu_pid_day_treatment["day_raw"]]
        )
        pfu_pid_day_treatment["_group_id"], pfu_group_day_uniques = pd.factorize(
            pfu_group_day_keys
        )
        n_pfu_group_day = len(pfu_group_day_uniques)

        pfu_group_day_draws = _mean_by_group_per_draw(
            draws=pfu_pid_day_draws,
            group_index=np.asarray(pfu_pid_day_treatment["_group_id"], dtype=int),
            n_groups=n_pfu_group_day,
        )
        pfu_group_day_group_ids = np.arange(n_pfu_group_day, dtype=int)
        pfu_group_day_meta = (
            pfu_pid_day_treatment.groupby("_group_id", as_index=False)
            .agg(
                treatment=("treatment", "first"),
                day_raw=("day_raw", "first"),
                day=("day", "first"),
                n_participants=("pid", "nunique"),
            )
            .reset_index(drop=True)
        )
        pfu_group_day_summary = _summarize_draws_by_group_id(
            pfu_group_day_draws,
            pfu_group_day_group_ids,
            "log10_pfu_g",
        )
        pfu_group_day_table = (
            pfu_group_day_meta.merge(pfu_group_day_summary, on="_group_id", how="inner")
            .sort_values(by=["treatment", "day_raw"])
            .reset_index(drop=True)
        )

    return {
        "sample": sample_table,
        "participant_day": participant_day_table,
        "group_day": group_day_table,
        "pfu_sample": pfu_sample_table,
        "pfu_participant_day": pfu_participant_day_table,
        "pfu_group_day": pfu_group_day_table,
    }
