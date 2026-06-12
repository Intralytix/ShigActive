from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar

import pandas as pd

from shigactive.study.dataset import ShigActiveStudyDataset


DatasetT = TypeVar("DatasetT")


class StudySlice(Protocol, Generic[DatasetT]):
    @property
    def slice_name(self) -> str: ...

    @property
    def slice_type(self) -> str: ...

    def apply(self, dataset: DatasetT) -> DatasetT: ...

    def metadata(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class IdentityStudySlice(Generic[DatasetT]):
    slice_name: str = "full_dataset"
    slice_type: str = "identity"

    def apply(self, dataset: DatasetT) -> DatasetT:
        return dataset

    def metadata(self) -> dict[str, Any]:
        return {}


def _filter_pid_rows(df: pd.DataFrame, *, keep_pids: set[int]) -> pd.DataFrame:
    if df.empty or "pid" not in df.columns:
        return df.copy()
    pid_series = pd.to_numeric(df["pid"], errors="coerce")
    return df.loc[pid_series.isin(keep_pids)].copy()


@dataclass(frozen=True)
class LeaveClinicalParticipantOut:
    excluded_pids: tuple[int, ...]
    slice_name: str = "leave_clinical_participant_out"
    slice_type: str = "leave_x_out"

    def __post_init__(self) -> None:
        normalized = tuple(sorted({int(pid) for pid in self.excluded_pids}))
        object.__setattr__(self, "excluded_pids", normalized)

    def apply(self, dataset: ShigActiveStudyDataset) -> ShigActiveStudyDataset:
        excluded = set(self.excluded_pids)
        if not excluded:
            return dataset

        participants = dataset.participants.copy()
        if "pid" not in participants.columns:
            raise ValueError("participants table is missing required column 'pid'")
        participant_pid = pd.to_numeric(participants["pid"], errors="coerce")
        keep_mask = participant_pid.notna() & ~participant_pid.astype(int).isin(
            excluded
        )
        filtered_participants = participants.loc[keep_mask].copy()
        keep_pids = set(filtered_participants["pid"].astype(int).tolist())

        filtered_cfu_samples = _filter_pid_rows(
            dataset.cfu_samples, keep_pids=keep_pids
        )
        if (
            not dataset.cfu_colony_counts.empty
            and "sample_index" in dataset.cfu_colony_counts.columns
            and "sample_index" in filtered_cfu_samples.columns
        ):
            keep_sample_index = set(
                filtered_cfu_samples["sample_index"].astype(int).tolist()
            )
            cfu_colony_counts = dataset.cfu_colony_counts.loc[
                pd.to_numeric(
                    dataset.cfu_colony_counts["sample_index"], errors="coerce"
                )
                .astype("Int64")
                .isin(keep_sample_index)
            ].copy()
        else:
            cfu_colony_counts = dataset.cfu_colony_counts.copy()

        return ShigActiveStudyDataset(
            participants=filtered_participants,
            stool_daily=_filter_pid_rows(dataset.stool_daily, keep_pids=keep_pids),
            stool_events=_filter_pid_rows(dataset.stool_events, keep_pids=keep_pids),
            cfu_samples=filtered_cfu_samples,
            cfu_colony_counts=cfu_colony_counts,
            abx=_filter_pid_rows(dataset.abx, keep_pids=keep_pids),
            participant_cohort=_filter_pid_rows(
                dataset.participant_cohort,
                keep_pids=keep_pids,
            ),
            study_calendar=dataset.study_calendar.copy(),
            endpoint_dataframe=_filter_pid_rows(
                dataset.endpoint_dataframe, keep_pids=keep_pids
            ),
            variant=dataset.variant,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "excluded_pids": list(self.excluded_pids),
            "excluded_count": len(self.excluded_pids),
        }
