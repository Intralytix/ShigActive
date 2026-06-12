from __future__ import annotations

import csv
import json
import re
import threading
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cmdstanpy as cmdstan
import numpy as np


DEFAULT_SIG_FIGS = 18
DEFAULT_NETCDF_COMPRESS_LEVEL = 4
_CMDSTAN_MODEL_CACHE: dict[Path, cmdstan.CmdStanModel] = {}
_CMDSTAN_MODEL_COMPILE_LOCKS: dict[Path, threading.Lock] = {}
_CMDSTAN_MODEL_LOCKS_GUARD = threading.Lock()


@dataclass
class RunArtifacts:
    output_dir: Path
    model_name: str
    model_path: Path
    data_path: Path
    summary_path: Path | None
    diagnose_path: Path | None
    netcdf_path: Path | None
    prior_diagnose_path: Path | None
    profile_paths: list[Path]
    profile_summary_paths: list[Path]
    run_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StanSamplingResult:
    artifacts: RunArtifacts
    posterior_fit: cmdstan.CmdStanMCMC | None
    prior_fit: cmdstan.CmdStanMCMC | None
    data: dict[str, Any]


def _cmdstan_model_compile_lock(stan_file: Path) -> threading.Lock:
    with _CMDSTAN_MODEL_LOCKS_GUARD:
        lock = _CMDSTAN_MODEL_COMPILE_LOCKS.get(stan_file)
        if lock is None:
            lock = threading.Lock()
            _CMDSTAN_MODEL_COMPILE_LOCKS[stan_file] = lock
        return lock


def profile_files_in_dir(output_dir: Path) -> set[Path]:
    return set(output_dir.glob("*profile_*.csv"))


def stan_dependency_mtime(stan_file: Path) -> float:
    latest_mtime = 0.0
    for candidate in stan_file.parent.glob("*.stan"):
        try:
            latest_mtime = max(latest_mtime, candidate.stat().st_mtime)
        except FileNotFoundError:
            continue
    return latest_mtime


def build_cmdstan_model(stan_file: Path) -> cmdstan.CmdStanModel:
    stan_file = Path(stan_file)
    compile_lock = _cmdstan_model_compile_lock(stan_file)
    with compile_lock:
        exe_file = stan_file.with_suffix("")
        force_compile = True
        if exe_file.exists():
            force_compile = exe_file.stat().st_mtime < stan_dependency_mtime(stan_file)
        cached_model = _CMDSTAN_MODEL_CACHE.get(stan_file)
        if cached_model is not None and not force_compile:
            return cached_model
        model = cmdstan.CmdStanModel(stan_file=stan_file, force_compile=force_compile)
        _CMDSTAN_MODEL_CACHE[stan_file] = model
        return model


def write_fit_outputs(
    fit: cmdstan.CmdStanMCMC,
    *,
    output_dir: Path,
    model_name: str,
    print_diagnose: bool,
    print_summary: bool,
) -> tuple[Path, Path]:
    summary_path = output_dir / f"{model_name}_summary.csv"
    summary_df = fit.summary()
    summary_df.to_csv(summary_path)

    diagnose_path = output_dir / f"{model_name}_diagnose.txt"
    diagnose_text = fit.diagnose() or ""
    diagnose_path.write_text(diagnose_text, encoding="utf-8")

    if print_diagnose:
        print(diagnose_text)
    if print_summary:
        max_rows = 20
        print(
            f"Summary preview (first {min(max_rows, len(summary_df))} rows of {len(summary_df)}):"
        )
        print(summary_df.head(max_rows).to_string())

    return summary_path, diagnose_path


def write_fit_outputs_timestamped(
    fit: cmdstan.CmdStanMCMC,
    *,
    output_dir: Path,
    model_name: str,
    fit_timestamp: str,
    print_diagnose: bool,
    print_summary: bool,
) -> tuple[Path, Path]:
    summary_path = output_dir / f"{model_name}-{fit_timestamp}-summary.csv"
    summary_df = fit.summary()
    summary_df.to_csv(summary_path)

    diagnose_path = output_dir / f"{model_name}-{fit_timestamp}-diagnose.txt"
    diagnose_text = fit.diagnose() or ""
    diagnose_path.write_text(diagnose_text, encoding="utf-8")

    if print_diagnose:
        print(diagnose_text)
    if print_summary:
        max_rows = 20
        print(
            f"Summary preview (first {min(max_rows, len(summary_df))} rows of {len(summary_df)}):"
        )
        print(summary_df.head(max_rows).to_string())

    return summary_path, diagnose_path


def write_profile_summary(
    profile_files: list[Path],
    *,
    output_dir: Path,
    model_name: str,
    label: str,
) -> Path | None:
    if not profile_files:
        return None

    totals: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "total_time": 0.0,
            "forward_time": 0.0,
            "reverse_time": 0.0,
            "autodiff_calls": 0.0,
            "no_autodiff_calls": 0.0,
            "rows": 0.0,
        }
    )

    for profile_file in profile_files:
        with profile_file.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                name = (row.get("name") or "").strip()
                if not name:
                    continue
                bucket = totals[name]
                bucket["total_time"] += float(row.get("total_time") or 0.0)
                bucket["forward_time"] += float(row.get("forward_time") or 0.0)
                bucket["reverse_time"] += float(row.get("reverse_time") or 0.0)
                bucket["autodiff_calls"] += float(row.get("autodiff_calls") or 0.0)
                bucket["no_autodiff_calls"] += float(row.get("no_autodiff_calls") or 0.0)
                bucket["rows"] += 1.0

    sorted_rows = sorted(totals.items(), key=lambda item: item[1]["total_time"], reverse=True)
    summary_path = output_dir / f"{model_name}_{label}_profile_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "name",
                "total_time",
                "forward_time",
                "reverse_time",
                "autodiff_calls",
                "no_autodiff_calls",
                "rows",
            ]
        )
        for name, values in sorted_rows:
            writer.writerow(
                [
                    name,
                    values["total_time"],
                    values["forward_time"],
                    values["reverse_time"],
                    int(values["autodiff_calls"]),
                    int(values["no_autodiff_calls"]),
                    int(values["rows"]),
                ]
            )

    return summary_path


def split_constant_data_and_attrs(data_dict: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    constant_data: dict[str, Any] = {}
    attrs: dict[str, Any] = {}
    skipped_keys: list[str] = []

    for key, value in data_dict.items():
        if isinstance(value, Path):
            attrs[f"stan_data__{key}"] = str(value)
            continue
        if isinstance(value, (str, bool, int, float)):
            attrs[f"stan_data__{key}"] = value
            continue
        if isinstance(value, (np.integer, np.floating)):
            attrs[f"stan_data__{key}"] = value.item()
            continue

        try:
            arr = np.asarray(value)
        except Exception:
            skipped_keys.append(str(key))
            continue

        if arr.ndim == 0:
            scalar = arr.item()
            if isinstance(scalar, (str, bool, int, float)):
                attrs[f"stan_data__{key}"] = scalar
                continue
            if isinstance(scalar, (np.integer, np.floating)):
                attrs[f"stan_data__{key}"] = scalar.item()
                continue

        if arr.dtype.kind in {"b", "i", "u", "f", "M", "m", "S", "U"}:
            constant_data[key] = arr
        else:
            skipped_keys.append(str(key))

    if skipped_keys:
        attrs["stan_data__skipped_keys"] = ",".join(sorted(skipped_keys))

    return constant_data, attrs


def sanitize_netcdf_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in attrs.items():
        if isinstance(value, bool):
            sanitized[key] = int(value)
        elif value is None:
            sanitized[key] = ""
        elif isinstance(value, (np.bool_,)):
            sanitized[key] = int(value)
        elif isinstance(value, (np.integer, np.floating)):
            sanitized[key] = value.item()
        elif isinstance(value, (str, int, float, np.str_)):
            sanitized[key] = value
        elif isinstance(value, Path):
            sanitized[key] = str(value)
        else:
            try:
                sanitized[key] = json.dumps(value)
            except Exception:
                sanitized[key] = str(value)
    return sanitized


def netcdf_compression_encoding(idata: Any) -> dict[str, Any]:
    compression = {"zlib": True, "complevel": DEFAULT_NETCDF_COMPRESS_LEVEL}
    if hasattr(idata, "subtree"):
        group_encoding: dict[str, dict[str, dict[str, Any]]] = {}
        for node in idata.subtree:
            if len(node.data_vars) == 0:
                continue
            group_encoding[node.path] = {
                var_name: dict(compression) for var_name in node.data_vars
            }
        return group_encoding
    return {var_name: dict(compression) for var_name in getattr(idata, "data_vars", {})}


def write_netcdf_compressed(idata: Any, path: Path) -> None:
    idata.to_netcdf(
        str(path),
        engine="h5netcdf",
        encoding=netcdf_compression_encoding(idata),
    )


def posterior_predictive_vars(
    posterior_fit: cmdstan.CmdStanMCMC,
    *,
    prior_fit: cmdstan.CmdStanMCMC | None = None,
) -> tuple[list[str], list[str]]:
    posterior_vars = set(posterior_fit.stan_variables().keys())
    candidates = sorted([name for name in posterior_vars if name.endswith("_rep")])
    if prior_fit is None:
        return candidates, []
    prior_vars = set(prior_fit.stan_variables().keys())
    shared = [name for name in candidates if name in prior_vars]
    return shared, shared


def fit_timestamp_from_csv_files(
    fit: cmdstan.CmdStanMCMC,
    *,
    model_name: str,
) -> str | None:
    pattern = re.compile(rf"{re.escape(model_name)}-(\d{{14}})(?:_\d+)?\.csv$")
    for path in fit.runset.csv_files:
        match = pattern.search(Path(path).name)
        if match is not None:
            return match.group(1)
    return None


def is_cmdstan_sample_csv(path: Path) -> bool:
    return bool(re.match(r".+-\d{14}(?:_\d+)?\.csv$", path.name))


def cleanup_stale_sample_csv_files(output_dir: Path, *, keep_csv_names: set[str]) -> None:
    for path in output_dir.glob("*.csv"):
        if not is_cmdstan_sample_csv(path):
            continue
        if path.name not in keep_csv_names:
            path.unlink(missing_ok=True)


def cleanup_current_sample_csv_files(*, csv_files: list[str]) -> None:
    for csv_path in csv_files:
        path = Path(csv_path)
        if not is_cmdstan_sample_csv(path):
            continue
        path.unlink(missing_ok=True)


def cleanup_stale_profile_files(output_dir: Path, *, keep_profile_names: set[str]) -> None:
    for path in profile_files_in_dir(output_dir):
        if path.name not in keep_profile_names:
            path.unlink(missing_ok=True)


def build_run_metadata(
    *,
    model_name: str,
    data_path: Path,
    stan_file: Path,
    posterior_fit: cmdstan.CmdStanMCMC,
    prior_fit: cmdstan.CmdStanMCMC | None,
    fit_uuid: str,
    run_group_uuid: str,
    parent_fit_uuid: str | None,
    action: str,
    task_family: str,
    extra_metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "model": model_name,
        "fit_uuid": fit_uuid,
        "run_group_uuid": run_group_uuid,
        "parent_fit_uuid": "" if parent_fit_uuid is None else parent_fit_uuid,
        "action": action,
        "task_family": task_family,
        "data_path": str(data_path),
        "stan_file": str(stan_file),
        "posterior_csv_files": ";".join(str(path) for path in posterior_fit.runset.csv_files),
        "has_prior_fit": bool(prior_fit is not None),
    }
    if prior_fit is not None:
        metadata["prior_csv_files"] = ";".join(str(path) for path in prior_fit.runset.csv_files)

    run_timestamp = fit_timestamp_from_csv_files(posterior_fit, model_name=model_name)
    if run_timestamp is not None:
        metadata["run_timestamp"] = run_timestamp
    if extra_metadata:
        metadata.update(extra_metadata)
    return metadata


def run_stan_sampling(
    *,
    model_name: str,
    stan_file: Path,
    data: dict[str, Any],
    data_path: Path,
    output_dir: Path,
    prior_stan_file: Path | None = None,
    prior_data: dict[str, Any] | None = None,
    chains: int = 4,
    iter_warmup: int = 1000,
    iter_sampling: int = 1000,
    seed: int | None = None,
    parallel_chains: int = 4,
    sig_figs: int = DEFAULT_SIG_FIGS,
    show_console: bool = True,
    save_profile: bool = False,
    print_diagnose: bool = True,
    print_summary: bool = True,
    dev_mode: bool = False,
    action: str = "fit",
    task_family: str = "model_fit",
    run_group_uuid: str | None = None,
    parent_fit_uuid: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
    compile_only: bool = False,
) -> StanSamplingResult:
    if sig_figs < 1 or sig_figs > 18:
        raise ValueError(f"sig_figs must be in [1, 18], got {sig_figs}")

    output_dir.mkdir(parents=True, exist_ok=True)
    fit_uuid = str(uuid.uuid4())
    resolved_run_group_uuid = run_group_uuid or fit_uuid

    model_obj = build_cmdstan_model(stan_file)
    prior_model_obj: cmdstan.CmdStanModel | None = None
    if prior_stan_file is not None:
        prior_model_obj = build_cmdstan_model(prior_stan_file)

    if compile_only:
        artifacts = RunArtifacts(
            output_dir=output_dir,
            model_name=model_name,
            model_path=stan_file,
            data_path=data_path,
            summary_path=None,
            diagnose_path=None,
            netcdf_path=None,
            prior_diagnose_path=None,
            profile_paths=[],
            profile_summary_paths=[],
            run_metadata={
                "fit_uuid": fit_uuid,
                "run_group_uuid": resolved_run_group_uuid,
                "action": action,
                "task_family": task_family,
                **(extra_metadata or {}),
            },
        )
        return StanSamplingResult(
            artifacts=artifacts,
            posterior_fit=None,
            prior_fit=None,
            data=data,
        )

    existing_posterior_profiles = profile_files_in_dir(output_dir)
    stan_data = {k: v for k, v in data.items() if not isinstance(v, str)}
    posterior_fit = model_obj.sample(
        data=stan_data,
        chains=chains,
        iter_warmup=iter_warmup,
        iter_sampling=iter_sampling,
        adapt_delta=0.95,
        max_treedepth=10,
        seed=seed,
        show_console=show_console,
        parallel_chains=parallel_chains,
        save_profile=save_profile,
        fixed_param=False,
        adapt_engaged=True,
        save_warmup=False,
        sig_figs=sig_figs,
        output_dir=output_dir,
    )
    posterior_profile_paths = sorted(profile_files_in_dir(output_dir) - existing_posterior_profiles)
    profile_paths: list[Path] = list(posterior_profile_paths)
    profile_summary_paths: list[Path] = []
    posterior_profile_summary_path = write_profile_summary(
        posterior_profile_paths,
        output_dir=output_dir,
        model_name=model_name,
        label="posterior",
    )
    if posterior_profile_summary_path is not None:
        profile_summary_paths.append(posterior_profile_summary_path)

    fit_timestamp = fit_timestamp_from_csv_files(posterior_fit, model_name=model_name) or "latest"
    if dev_mode:
        summary_path, diagnose_path = write_fit_outputs_timestamped(
            posterior_fit,
            output_dir=output_dir,
            model_name=model_name,
            fit_timestamp=fit_timestamp,
            print_diagnose=print_diagnose,
            print_summary=print_summary,
        )
    else:
        summary_path, diagnose_path = write_fit_outputs(
            posterior_fit,
            output_dir=output_dir,
            model_name=model_name,
            print_diagnose=print_diagnose,
            print_summary=print_summary,
        )

    prior_fit: cmdstan.CmdStanMCMC | None = None
    prior_diagnose_path: Path | None = None
    if prior_model_obj is not None:
        prior_output_dir = output_dir / "prior"
        prior_output_dir.mkdir(parents=True, exist_ok=True)
        existing_prior_profiles = profile_files_in_dir(prior_output_dir)
        prior_stan_data = {
            k: v for k, v in (prior_data if prior_data is not None else data).items() if not isinstance(v, str)
        }
        prior_fit = prior_model_obj.sample(
            data=prior_stan_data,
            chains=chains,
            iter_warmup=iter_warmup,
            iter_sampling=iter_sampling,
            adapt_delta=0.9,
            seed=seed,
            show_console=show_console,
            parallel_chains=parallel_chains,
            save_profile=save_profile,
            fixed_param=False,
            adapt_engaged=True,
            save_warmup=False,
            sig_figs=sig_figs,
            output_dir=prior_output_dir,
        )
        prior_profile_paths = sorted(profile_files_in_dir(prior_output_dir) - existing_prior_profiles)
        profile_paths.extend(prior_profile_paths)
        prior_profile_summary_path = write_profile_summary(
            prior_profile_paths,
            output_dir=prior_output_dir,
            model_name=model_name,
            label="prior",
        )
        if prior_profile_summary_path is not None:
            profile_summary_paths.append(prior_profile_summary_path)
        if dev_mode:
            prior_timestamp = fit_timestamp_from_csv_files(prior_fit, model_name=f"{model_name}_prior") or "latest"
            prior_diagnose_path = prior_output_dir / f"{model_name}_prior-{prior_timestamp}-diagnose.txt"
        else:
            prior_diagnose_path = prior_output_dir / f"{model_name}_prior_diagnose.txt"
        prior_diagnose_text = prior_fit.diagnose() or ""
        prior_diagnose_path.write_text(prior_diagnose_text, encoding="utf-8")
        if print_diagnose:
            print(prior_diagnose_text)

    run_metadata = build_run_metadata(
        model_name=model_name,
        data_path=data_path,
        stan_file=stan_file,
        posterior_fit=posterior_fit,
        prior_fit=prior_fit,
        fit_uuid=fit_uuid,
        run_group_uuid=resolved_run_group_uuid,
        parent_fit_uuid=parent_fit_uuid,
        action=action,
        task_family=task_family,
        extra_metadata=extra_metadata,
    )

    if not dev_mode:
        cleanup_stale_sample_csv_files(
            output_dir,
            keep_csv_names={Path(path).name for path in posterior_fit.runset.csv_files},
        )
        cleanup_stale_profile_files(
            output_dir,
            keep_profile_names={path.name for path in [*profile_paths, *profile_summary_paths]},
        )
    if prior_fit is not None and not dev_mode:
        prior_output_dir = output_dir / "prior"
        cleanup_stale_sample_csv_files(
            prior_output_dir,
            keep_csv_names={Path(path).name for path in prior_fit.runset.csv_files},
        )
        keep_prior_profiles = {
            path.name
            for path in [*profile_paths, *profile_summary_paths]
            if path.parent == prior_output_dir
        }
        cleanup_stale_profile_files(prior_output_dir, keep_profile_names=keep_prior_profiles)

    artifacts = RunArtifacts(
        output_dir=output_dir,
        model_name=model_name,
        model_path=stan_file,
        data_path=data_path,
        summary_path=summary_path,
        diagnose_path=diagnose_path,
        netcdf_path=None,
        prior_diagnose_path=prior_diagnose_path,
        profile_paths=profile_paths,
        profile_summary_paths=profile_summary_paths,
        run_metadata=run_metadata,
    )
    return StanSamplingResult(
        artifacts=artifacts,
        posterior_fit=posterior_fit,
        prior_fit=prior_fit,
        data=data,
    )
