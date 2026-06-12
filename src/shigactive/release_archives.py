from __future__ import annotations

import hashlib
import json
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from shigactive.analysis.run_catalog import discover_runs


MODEL_ARCHIVE_NAMES = {
    "timeseries_glm": "timeseries_glm_fits.tar.gz",
    "endpoint_cut_model": "endpoint_cut_model_fits.tar.gz",
    "aggregate_glm": "aggregate_glm_fits.tar.gz",
    "cfu_estimator": "cfu_estimator_fits.tar.gz",
}


@dataclass(frozen=True)
class ReleaseArchive:
    model: str
    archive_path: Path
    checksum_path: Path
    manifest_path: Path
    artifact_paths: list[Path]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_to_outputs(path: Path, *, outputs_dir: Path) -> Path:
    try:
        return path.relative_to(outputs_dir)
    except ValueError as exc:
        raise ValueError(f"Artifact path is not under outputs_dir: {path}") from exc


def _is_endpoint_cut_auxiliary_path(path: Path) -> bool:
    return any(part.startswith("cut_draw_") for part in path.parts)


def _model_roots(*, outputs_dir: Path, model: str) -> list[Path]:
    stan_results_dir = outputs_dir / "stan_results"
    if not stan_results_dir.exists():
        return []

    roots: list[Path] = []
    for candidate in stan_results_dir.iterdir():
        if not candidate.is_dir():
            continue
        if candidate.name == model or candidate.name.startswith(f"{model}_"):
            roots.append(candidate)
    return sorted(roots, key=lambda path: str(path))


def _metadata_artifact(path: Path) -> bool:
    name = path.name
    if name.endswith(".json"):
        return True
    if name.endswith("_summary.csv") or name.endswith("_diagnose.txt"):
        return True
    if "profile_summary" in name and name.endswith(".csv"):
        return True
    return False


def _model_artifact_paths(*, outputs_dir: Path, model: str) -> list[Path]:
    paths: set[Path] = set()

    for run in discover_runs(outputs_dir=outputs_dir, model=model):
        paths.add(run.netcdf_path.resolve())

    for root in _model_roots(outputs_dir=outputs_dir, model=model):
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if model == "endpoint_cut_model" and _is_endpoint_cut_auxiliary_path(
                path.relative_to(root)
            ):
                continue
            if path.suffix == ".nc" or _metadata_artifact(path):
                paths.add(path.resolve())
                continue
            if model == "cfu_estimator" and path.suffix in {".csv", ".txt"}:
                paths.add(path.resolve())

    return sorted(paths, key=lambda path: str(_relative_to_outputs(path, outputs_dir=outputs_dir)))


def build_release_archives(
    *,
    outputs_dir: Path,
    output_dir: Path,
    allow_empty: bool = False,
) -> list[ReleaseArchive]:
    """Build GitHub Release-ready fit artifact archives grouped by model."""
    outputs_dir = outputs_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    archives: list[ReleaseArchive] = []
    for model, archive_name in MODEL_ARCHIVE_NAMES.items():
        artifact_paths = _model_artifact_paths(outputs_dir=outputs_dir, model=model)
        if not artifact_paths:
            if allow_empty:
                continue
            raise FileNotFoundError(
                f"No release fit artifacts found for {model} under {outputs_dir / 'stan_results'}"
            )

        archive_path = output_dir / archive_name
        with tarfile.open(archive_path, "w:gz") as archive:
            for path in artifact_paths:
                archive.add(path, arcname=_relative_to_outputs(path, outputs_dir=outputs_dir))

        archive_sha256 = _sha256_file(archive_path)
        checksum_path = archive_path.with_suffix(archive_path.suffix + ".sha256")
        checksum_path.write_text(
            f"{archive_sha256}  {archive_path.name}\n",
            encoding="utf-8",
        )

        files = []
        for path in artifact_paths:
            files.append(
                {
                    "path": str(_relative_to_outputs(path, outputs_dir=outputs_dir)),
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
            )

        manifest_path = Path(f"{archive_path}.manifest.json")
        manifest_path.write_text(
            json.dumps(
                {
                    "archive": archive_path.name,
                    "archive_sha256": archive_sha256,
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "model": model,
                    "outputs_dir": str(outputs_dir),
                    "files": files,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        archives.append(
            ReleaseArchive(
                model=model,
                archive_path=archive_path,
                checksum_path=checksum_path,
                manifest_path=manifest_path,
                artifact_paths=artifact_paths,
            )
        )

    return archives
