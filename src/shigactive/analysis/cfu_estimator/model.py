from __future__ import annotations

from pathlib import Path
from typing import Any

import cmdstanpy as cmdstan
import pandas as pd

from shigactive.analysis.base import ShigActiveModel
from shigactive.munging.cfu_tables import (
    prepare_cfu_measurement_tables,
    prepare_pfu_measurement_tables,
)
from shigactive.munging.cfu_estimation import summarize_cfu_draws
from shigactive.analysis.stan import run_stan_sampling
from shigactive.workflow import ActionResult, ModelExecutionContext


class CfuEstimatorModel(ShigActiveModel):
    name = "cfu_estimator"
    settings_key = "cfu_estimator"

    @classmethod
    def posterior_stan_file(cls) -> Path:
        return cls.stan_path("cfu_estimator.stan")

    def build_data(self, *, outputs_dir: Path) -> dict[str, Any]:
        """Build the Stan data dictionary for the CFU measurement model.

        Contract:
        - CFU sample and colony count tables must both be non-empty.
        - `plate_sample` references 1-based sample indices into the returned CFU samples.
        - PFU tables may be empty; in that case all PFU dimensions and vectors are zero-length.
        - CFU and PFU components are assembled independently from cleaned parquet inputs.
        """
        samples, counts, dilution_factor = prepare_cfu_measurement_tables(
            outputs_dir=outputs_dir
        )
        sample_indices = samples["sample_index"].astype(int).tolist()
        expected_sample_indices = list(range(1, int(samples.shape[0]) + 1))
        if sample_indices != expected_sample_indices:
            raise ValueError(
                "cfu_estimator requires cfu_samples.sample_index to be contiguous 1..S"
            )
        unknown_count_samples = sorted(
            set(counts["sample_index"].astype(int).tolist()).difference(sample_indices)
        )
        if unknown_count_samples:
            raise ValueError(
                "cfu_colony_counts references unknown cfu_samples.sample_index values: "
                + ", ".join(str(value) for value in unknown_count_samples)
            )
        pfu_samples, pfu = prepare_pfu_measurement_tables(outputs_dir=outputs_dir)

        pfu_observed = pfu[pfu["observation_type"] == "observed"].copy()
        pfu_right = pfu[pfu["observation_type"] == "right_censored"].copy()

        pfu_observed_counts = (
            pd.to_numeric(pfu_observed.get("pfu"), errors="coerce").round().astype("Int64")
            if not pfu_observed.empty
            else pd.Series(dtype="Int64")
        )
        if not pfu_observed_counts.empty and pfu_observed_counts.isna().any():
            raise ValueError("Observed PFU rows contain missing numeric count values")

        return {
            "S": int(samples.shape[0]),
            "P": int(counts.shape[0]),
            "plate_sample": counts["sample_index"].astype(int).tolist(),
            "counts": counts["count"].astype(int).tolist(),
            "dilution_factor": dilution_factor.astype(float).tolist(),
            "agar_is_ss": (counts["agar_type"] == "SS").astype(int).tolist(),
            "direct_growth": samples["direct"].astype(int).tolist(),
            "enrichment_growth": samples["enrichment"].astype(int).tolist(),
            "S_pfu": int(pfu_samples.shape[0]),
            "pfu_sample_pid": pfu_samples.get("pid", pd.Series(dtype=int)).astype(int).tolist(),
            "pfu_sample_day": pfu_samples.get("day", pd.Series(dtype=int)).astype(int).tolist(),
            "pfu_sample_day_raw": pfu_samples.get("day_raw", pd.Series(dtype=int)).astype(int).tolist(),
            "P_pfu_obs": int(pfu_observed.shape[0]),
            "pfu_obs_sample": pfu_observed.get("pfu_sample_index", pd.Series(dtype=int)).astype(int).tolist(),
            "pfu_obs_counts": pfu_observed_counts.astype(int).tolist(),
            "pfu_obs_exposure_g": pfu_observed.get("exposure_g", pd.Series(dtype=float)).astype(float).tolist(),
            "P_pfu_right": int(pfu_right.shape[0]),
            "pfu_right_sample": pfu_right.get("pfu_sample_index", pd.Series(dtype=int)).astype(int).tolist(),
            "pfu_right_lower": [30] * int(pfu_right.shape[0]),
            "pfu_right_exposure_g": pfu_right.get("exposure_g", pd.Series(dtype=float)).astype(float).tolist(),
        }

    def fit(self, context: ModelExecutionContext, settings: Any) -> ActionResult:
        model_settings = self.model_settings(settings)
        runner = model_settings.runner
        outputs_dir = Path(settings.study.outputs_dir)
        output_dir = outputs_dir / "stan_results" / self.name
        data = self.build_data(outputs_dir=outputs_dir)

        result = run_stan_sampling(
            model_name=self.name,
            stan_file=self.posterior_stan_file(),
            data=data,
            data_path=outputs_dir,
            output_dir=output_dir,
            chains=runner.chains,
            iter_warmup=runner.warmup,
            iter_sampling=runner.sampling,
            parallel_chains=runner.parallel_chains,
            seed=runner.seed,
            sig_figs=runner.sig_figs,
            show_console=runner.show_console,
            action="fit",
            task_family="model_fit",
            extra_metadata={
                "study": context.study_context.study_name,
                "config_path": str(context.study_context.config_path),
            },
        )

        artifacts = self.artifact_paths_from_run(result.artifacts)
        if result.posterior_fit is not None:
            artifacts.extend(self._write_posterior_tables(posterior_fit=result.posterior_fit, outputs_dir=outputs_dir))

        return ActionResult(
            action="fit",
            study=context.study_context.study_name,
            model=self.name,
            message="cfu_estimator fit completed",
            artifacts=artifacts,
            metadata={
                "output_dir": str(result.artifacts.output_dir),
                "fit_uuid": result.artifacts.run_metadata.get("fit_uuid", ""),
            },
        )

    def _write_posterior_tables(
        self,
        *,
        posterior_fit: cmdstan.CmdStanMCMC,
        outputs_dir: Path,
    ) -> list[Path]:
        dataset_dir = outputs_dir / "dataset"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        tables = summarize_cfu_draws(
            outputs_dir=outputs_dir,
            log10_draws=posterior_fit.stan_variable("log10_cfu_g"),
            pfu_log10_draws=posterior_fit.stan_variable("log10_pfu_g"),
        )
        paths = {
            "sample": dataset_dir / "cfu_estimates.parquet",
            "participant_day": dataset_dir / "cfu_participant_day_posterior.parquet",
            "group_day": dataset_dir / "cfu_group_day_posterior.parquet",
            "pfu_sample": dataset_dir / "pfu_estimates.parquet",
            "pfu_participant_day": dataset_dir / "pfu_participant_day_posterior.parquet",
            "pfu_group_day": dataset_dir / "pfu_group_day_posterior.parquet",
        }
        for key, path in paths.items():
            tables[key].to_parquet(path, index=False)
        return list(paths.values())
