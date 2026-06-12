from __future__ import annotations

from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import pandas as pd

from shigactive.analysis.base import ShigActiveModel
from shigactive.config import DEFAULT_OUTPUTS_DIR
from shigactive.munging.cfu_tables import prepare_cfu_measurement_tables
from shigactive.munging.dataset import load_table
from shigactive.munging.stool_tables import (
    load_endpoint_timeseries_table,
    load_stool_table,
    raise_if_day_zero,
)
from shigactive.analysis.stan import (
    posterior_predictive_vars,
    run_stan_sampling,
    sanitize_netcdf_attrs,
    split_constant_data_and_attrs,
    write_netcdf_compressed,
)
from shigactive.workflow import ActionResult, ModelExecutionContext


class AggregateGlmModel(ShigActiveModel):
    name = "aggregate_glm"
    settings_key = "aggregate_glm"
    DEFAULT_PRIORS: dict[str, float] = {
        "prior_treatment_effect_sd": 3.0,
        "prior_severity_sigma_sd": 1.0,
        "prior_cutpoints_sd": 3.0,
        "prior_categorical_stool_loading_sd": 2.0,
        "prior_stool_count_intercept_sd": 2.0,
        "prior_phi_cnt_rate": 3.0,
        "prior_dysentery_intercept_sd": 1.0,
        "prior_dysentery_loading_sd": 1.0,
        "prior_w_int_mean": 4.605,
        "prior_w_int_sd": 1.0,
        "prior_w_load_sd": 1.0,
        "prior_w_sigma_rate": 0.5,
        "prior_cfu_int_mean": 0.0,
        "prior_cfu_int_sd": 2.0,
        "prior_cfu_load_sd": 2.0,
        "prior_cfu_sample_sigma_rate": 1.0,
        "prior_conversion_factor_sd": 1.0,
        "prior_alpha_direct_sd": 10.0,
        "prior_alpha_enrich_sd": 10.0,
        "prior_beta_direct_sd": 3.0,
        "prior_beta_enrich_sd": 3.0,
        "prior_onset_intercept_sd": 2.0,
        "prior_onset_loading_sd": 1.0,
        "prior_offset_intercept_sd": 2.0,
        "prior_offset_loading_sd": 1.0,
    }

    @classmethod
    def posterior_stan_file(cls) -> Path:
        return cls.stan_path("aggregate_glm.stan")

    @classmethod
    def prior_stan_file(cls) -> Path:
        return cls.stan_path("aggregate_glm_prior.stan")

    def build_data(
        self,
        *,
        outputs_dir: Path | None,
        variant: str,
        endpoint_definition: str = "any3_maclennan",
        study_length_days: float = 11.0,
        prior_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the Stan data dictionary for aggregate_glm.

        Contract:
        - Participant IDs are remapped to contiguous 1-based Stan IDs.
        - Stool event summaries are restricted to the configured summary window and grades 3/4/5.
        - CFU samples are restricted to the acute phase (`day < 15`).
        - Endpoint onset/offset process fields are derived from the canonical endpoint timeseries artifact.
        - Unknown prior override keys raise KeyError.
        """
        outputs_dir = outputs_dir or DEFAULT_OUTPUTS_DIR
        participants = load_table("participants", outputs_dir=outputs_dir)
        participants = participants.sort_values("pid")
        participant_pid_values = participants["pid"].astype(int).tolist()
        pid_to_stan = {pid: index + 1 for index, pid in enumerate(participant_pid_values)}
        treatment = participants["treatment"].tolist()
        n_participants = len(treatment)

        stool_events = load_stool_table("stool_events", outputs_dir=outputs_dir, variant=variant)
        raise_if_day_zero(stool_events["day"], "stool_events.day")
        stool_events = stool_events[
            stool_events["day"].between(-1, 9) & stool_events["grade"].isin([3, 4, 5])
        ].copy()

        summary_pid_raw = stool_events["pid"].astype(int).tolist()
        summary_pid = [pid_to_stan[pid] for pid in summary_pid_raw]
        summary_grade = (stool_events["grade"].astype(int) - 2).tolist()
        summary_weight = stool_events["weight"].astype(float).tolist()
        summary_dysentery = stool_events["dysentery"].astype(int).tolist()

        summary_loose_count = [0] * n_participants
        for participant_stan_id in summary_pid:
            summary_loose_count[participant_stan_id - 1] += 1

        samples, counts, _ = prepare_cfu_measurement_tables(outputs_dir=outputs_dir)
        samples = samples[samples["day"] < 15].copy()
        sample_id_to_local = {
            int(sample_id): local_index + 1
            for local_index, sample_id in enumerate(samples["sample_index"].astype(int).tolist())
        }
        counts = counts[counts["sample_index"].isin(sample_id_to_local)].copy()
        counts["plate_sample_local"] = counts["sample_index"].map(sample_id_to_local)
        if counts["plate_sample_local"].isna().any():
            raise ValueError("Found plate counts referencing unmatched CFU sample index")
        counts["plate_sample_local"] = counts["plate_sample_local"].astype(int)

        endpoint_dataframe = load_endpoint_timeseries_table(outputs_dir=outputs_dir, variant=variant)
        if endpoint_dataframe.empty:
            raise ValueError("endpoint timeseries table is empty; cannot build aggregate_glm data")
        if endpoint_definition not in endpoint_dataframe.columns:
            raise KeyError(
                f"endpoint timeseries table is missing endpoint definition column {endpoint_definition!r}"
            )

        tau_hours = study_length_days * 24.0
        onset_pid: list[int] = []
        onset_time: list[float] = []
        never_on_pid: list[int] = []
        never_on_followup_time: list[float] = []
        offset_pid: list[int] = []
        illness_duration: list[float] = []

        day_column = "study_day" if "study_day" in endpoint_dataframe.columns else "day"
        endpoint = endpoint_dataframe[["pid", day_column, "hour_in_day", endpoint_definition]].copy()
        endpoint["time_hours"] = endpoint[day_column].astype(float) * 24.0 + endpoint["hour_in_day"].astype(float)
        endpoint = endpoint.sort_values(["pid", "time_hours"])

        for pid, group in endpoint.groupby("pid"):
            onsets = group[group[endpoint_definition] == 1]
            if not onsets.empty:
                first_onset_time = float(onsets.iloc[0]["time_hours"])
                onset_pid.append(pid_to_stan[int(pid)])
                onset_time.append(first_onset_time)
                offsets = group[(group[endpoint_definition] == 0) & (group["time_hours"] > first_onset_time)]
                if not offsets.empty:
                    first_offset_time = float(offsets.iloc[0]["time_hours"])
                    offset_pid.append(pid_to_stan[int(pid)])
                    illness_duration.append(first_offset_time - first_onset_time)
            else:
                never_on_pid.append(pid_to_stan[int(pid)])
                never_on_followup_time.append(tau_hours)

        processed_pids = set(onset_pid) | set(never_on_pid)
        for pid in participant_pid_values:
            participant_stan_id = pid_to_stan[int(pid)]
            if participant_stan_id not in processed_pids:
                never_on_pid.append(participant_stan_id)
                never_on_followup_time.append(tau_hours)

        data = {
            "N": n_participants,
            "treatment": treatment,
            "stool_loose_count": summary_loose_count,
            "M": len(summary_pid),
            "pid": summary_pid,
            "grade": summary_grade,
            "weight": summary_weight,
            "dysentery": summary_dysentery,
            "S": int(samples.shape[0]),
            "cfu_sample_pid": samples["pid"].astype(int).map(pid_to_stan).tolist(),
            "direct_growth": samples["direct"].astype(int).tolist(),
            "enrichment_growth": samples["enrichment"].astype(int).tolist(),
            "P": int(counts.shape[0]),
            "plate_sample": counts["plate_sample_local"].astype(int).tolist(),
            "counts": counts["count"].astype(int).tolist(),
            "dilution_factor": counts["dilution"].astype(float).tolist(),
            "agar_is_ss": (counts["agar_type"] == "SS").astype(int).tolist(),
            "N_onset": len(onset_pid),
            "onset_pid": onset_pid,
            "onset_time": onset_time,
            "N_never_on": len(never_on_pid),
            "never_on_pid": never_on_pid,
            "never_on_followup_time": never_on_followup_time,
            "N_offset": len(offset_pid),
            "offset_pid": offset_pid,
            "illness_duration": illness_duration,
            "compute_likelihood": 1,
            "compute_gq": 1,
        }

        priors = dict(self.DEFAULT_PRIORS)
        if prior_overrides:
            unknown_keys = sorted(k for k in prior_overrides.keys() if k not in priors)
            if unknown_keys:
                raise KeyError(
                    "Unknown aggregate_glm prior override keys: " + ", ".join(unknown_keys)
                )
            priors.update(prior_overrides)
        data.update(priors)
        return data

    def fit(self, context: ModelExecutionContext, settings: Any) -> ActionResult:
        model_settings = self.model_settings(settings)
        runner = model_settings.runner
        outputs_dir = Path(settings.study.outputs_dir)
        output_dir = outputs_dir / "stan_results" / self.name

        data = self.build_data(outputs_dir=outputs_dir, variant=settings.study.variant)
        prior_data = dict(data)

        result = run_stan_sampling(
            model_name=self.name,
            stan_file=self.posterior_stan_file(),
            prior_stan_file=self.prior_stan_file(),
            data=data,
            prior_data=prior_data,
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
                "variant": settings.study.variant,
            },
        )

        if result.posterior_fit is None or result.prior_fit is None:
            artifacts = result.artifacts
        else:
            result.artifacts.netcdf_path = self._export_inference(
                posterior_fit=result.posterior_fit,
                prior_fit=result.prior_fit,
                data=result.data,
                output_dir=output_dir,
                run_metadata=result.artifacts.run_metadata,
            )
            artifacts = result.artifacts

        return ActionResult(
            action="fit",
            study=context.study_context.study_name,
            model=self.name,
            message="aggregate_glm fit completed",
            artifacts=self.artifact_paths_from_run(artifacts),
            metadata={
                "output_dir": str(artifacts.output_dir),
                "fit_uuid": artifacts.run_metadata.get("fit_uuid", ""),
            },
        )

    def _export_inference(
        self,
        *,
        posterior_fit: Any,
        prior_fit: Any,
        data: dict[str, Any],
        output_dir: Path,
        run_metadata: dict[str, Any],
    ) -> Path:
        treatment = np.asarray(data["treatment"], dtype=int)
        n = int(data["N"])
        m = int(data["M"])
        pid = np.asarray(data["pid"], dtype=int)
        weight = np.asarray(data["weight"], dtype=float)
        stool_counts = np.asarray(data["stool_loose_count"], dtype=int)
        total_weight = np.zeros(n, dtype=float)
        for participant, value in zip(pid, weight):
            total_weight[participant - 1] += float(value)
        weight_mean_obs = np.zeros_like(total_weight, dtype=float)
        np.divide(total_weight, stool_counts, out=weight_mean_obs, where=stool_counts > 0)

        s = int(data.get("S", 0))
        requested_predictive = [
            "stool_loose_count_rep",
            "grade_rep",
            "dysentery_rep",
            "weight_mean_rep",
        ]
        observed_data = {
            "stool_loose_count": stool_counts,
            "grade": np.asarray(data["grade"], dtype=int),
            "dysentery": np.asarray(data["dysentery"], dtype=int),
            "weight_mean": np.asarray(weight_mean_obs, dtype=float),
        }
        coords = {
            "participant": list(range(1, n + 1)),
            "stool_event": list(range(1, m + 1)),
            "cfu_sample": list(range(1, s + 1)),
            "cutpoint": [1, 2],
        }
        dims = {
            "stool_loose_count": ["participant"],
            "grade": ["stool_event"],
            "dysentery": ["stool_event"],
            "weight_mean": ["participant"],
            "z_severity": ["participant"],
            "severity": ["participant"],
            "cutpoints": ["cutpoint"],
            "stool_loose_count_rep": ["participant"],
            "grade_rep": ["stool_event"],
            "dysentery_rep": ["stool_event"],
            "weight_mean_rep": ["participant"],
            "log10_cfu_g": ["cfu_sample"],
        }
        posterior_vars = set(posterior_fit.stan_variables().keys())
        prior_vars = set(prior_fit.stan_variables().keys())
        posterior_predictive = [name for name in requested_predictive if name in posterior_vars]
        prior_predictive = [name for name in requested_predictive if name in prior_vars]

        constant_data, extra_attrs = split_constant_data_and_attrs(data)
        idata = az.from_cmdstanpy(
            posterior=posterior_fit,
            posterior_predictive=posterior_predictive,
            prior=prior_fit,
            prior_predictive=prior_predictive,
            observed_data=observed_data,
            constant_data=constant_data,
            coords=coords,
            dims=dims,
            save_warmup=False,
        )
        idata.attrs.update(sanitize_netcdf_attrs(extra_attrs))
        idata.attrs.update(sanitize_netcdf_attrs(run_metadata))
        for group_name in ("posterior_predictive", "prior_predictive"):
            group = getattr(idata, group_name, None)
            if group is None:
                continue
            for var_name in ("stool_loose_count_rep", "grade_rep", "dysentery_rep"):
                if var_name in group:
                    group[var_name] = group[var_name].astype(int)
        netcdf_path = output_dir / f"{self.name}_fit.nc"
        write_netcdf_compressed(idata, netcdf_path)
        return netcdf_path
