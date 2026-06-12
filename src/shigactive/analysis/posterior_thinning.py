from __future__ import annotations

from pathlib import Path
from typing import Any

import cmdstanpy as stan
import numpy as np


def posterior_csv_files_from_metadata(metadata: dict[str, Any]) -> list[Path]:
    csv_field = str(metadata.get("posterior_csv_files", "")).strip()
    if not csv_field:
        return []
    return [Path(token) for token in csv_field.split(";") if token.strip()]


def stan_data_from_idata(idata: Any) -> dict[str, Any]:
    data: dict[str, Any] = {}
    constant_data = getattr(idata, "constant_data", None)
    if constant_data is not None:
        for var_name, data_array in constant_data.ds.data_vars.items():
            values = np.asarray(data_array.values)
            data[var_name] = values.item() if values.ndim == 0 else values

    attrs = dict(getattr(idata, "attrs", {}))
    for key, value in attrs.items():
        if not str(key).startswith("stan_data__"):
            continue
        raw_key = str(key)[11:]
        if raw_key == "skipped_keys":
            continue
        data[raw_key] = value
    return data


class PreparedPosteriorSource:
    def __init__(
        self,
        *,
        stan_file: Path,
        data_dict: dict[str, Any],
        posterior_csv_files: list[Path],
        label: str = "posterior_source",
    ) -> None:
        self.stan_file = Path(stan_file)
        self.data_dict = dict(data_dict)
        self.posterior_csv_files = list(posterior_csv_files)
        self.label = str(label)
        self._cmdstan_fit: Any | None = None
        self._draw_shape: tuple[int, int] | None = None
        self.stats: dict[str, float | int] = {
            "cmdstan_fit_load_count": 0,
            "cmdstan_fit_load_sec": 0.0,
            "selection_call_count": 0,
            "selection_call_sec": 0.0,
        }

    def load_cmdstan_fit(self) -> Any:
        if self._cmdstan_fit is None:
            self._cmdstan_fit = stan.from_csv([str(path) for path in self.posterior_csv_files])
            self.stats["cmdstan_fit_load_count"] += 1
        return self._cmdstan_fit

    def draw_shape(self) -> tuple[int, int]:
        if self._draw_shape is None:
            fit = self.load_cmdstan_fit()
            draws = fit.draws(concat_chains=False)
            self._draw_shape = (int(draws.shape[1]), int(draws.shape[0]))
        return self._draw_shape

    def candidate_draw_count(self) -> int:
        n_chains, n_draws = self.draw_shape()
        return int(n_chains * n_draws)


def prepare_posterior_source(
    *,
    stan_file: Path,
    data_dict: dict[str, Any],
    posterior_csv_files: list[Path],
    label: str = "posterior_source",
) -> PreparedPosteriorSource:
    return PreparedPosteriorSource(
        stan_file=stan_file,
        data_dict=data_dict,
        posterior_csv_files=posterior_csv_files,
        label=label,
    )


def select_positions_from_source(
    *,
    source: PreparedPosteriorSource,
    method: str,
    m: int,
    seed: int | None = None,
) -> dict[str, Any]:
    normalized_method = str(method).strip().lower()
    if normalized_method != "random":
        raise ValueError("Draw selection method must be 'random'")
    if m <= 0:
        raise ValueError("Requested posterior draw count must be >= 1")

    candidate_draw_count = source.candidate_draw_count()
    if m > candidate_draw_count:
        raise ValueError(
            f"Requested {m} draws from only {candidate_draw_count} posterior draws"
        )

    n_chains, n_draws = source.draw_shape()
    rng = np.random.default_rng(None if seed is None else int(seed))
    selected_positions = np.asarray(
        rng.choice(candidate_draw_count, size=m, replace=False),
        dtype=int,
    )
    source.stats["selection_call_count"] += 1
    return {
        "method": normalized_method,
        "selected_positions": selected_positions,
        "selected_chain": selected_positions // n_draws,
        "selected_draw": selected_positions % n_draws,
        "candidate_draw_count": candidate_draw_count,
        "upar_dimension": None,
    }


def select_posterior_draw_positions(
    *,
    method: str,
    m: int,
    seed: int | None = None,
    posterior_csv_files: list[Path] | None = None,
    stan_file: Path | None = None,
    data_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if posterior_csv_files is None or stan_file is None or data_dict is None:
        raise ValueError("Draw selection requires Stan file, data, and posterior CSV files")
    source = prepare_posterior_source(
        stan_file=stan_file,
        data_dict=data_dict,
        posterior_csv_files=posterior_csv_files,
    )
    return select_positions_from_source(
        source=source,
        method=method,
        m=m,
        seed=seed,
    )
