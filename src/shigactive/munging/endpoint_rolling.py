from __future__ import annotations

from pathlib import Path

from shigactive.munging.endpoint_time_fraction import build_exact_endpoint_timeseries_table


def build_endpoint_timeseries_table(
    *,
    outputs_dir: Path | None = None,
    variant: str = "adjud",
    fixed_day_start: int = -1,
    fixed_day_end: int = 10,
    resolution_minutes: int = 60,
):
    return build_exact_endpoint_timeseries_table(
        outputs_dir=outputs_dir,
        variant=variant,
        fixed_day_start=fixed_day_start,
        fixed_day_end=fixed_day_end,
        resolution_minutes=resolution_minutes,
    )


def write_endpoint_timeseries_artifacts(
    *,
    output_dataset_dir: Path,
    outputs_dir: Path | None = None,
    variants: tuple[str, ...] = ("adjud", "non"),
) -> list[Path]:
    output_dataset_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []
    for variant in variants:
        table = build_endpoint_timeseries_table(
            outputs_dir=outputs_dir,
            variant=variant,
        )
        path = output_dataset_dir / f"endpoint_timeseries_60min_{variant}.parquet"
        table.to_parquet(path, index=False)
        written_paths.append(path)
    return written_paths
