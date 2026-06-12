from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from shigactive.study.slices import LeaveClinicalParticipantOut


@dataclass(frozen=True)
class PriorProfile:
    name: str
    overrides: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def metadata(self) -> dict[str, Any]:
        return {
            "prior_profile_name": self.name,
            "prior_profile_description": self.description,
            "prior_profile_overrides": dict(self.overrides),
        }


def default_timeseries_glm_prior_profiles() -> dict[str, PriorProfile]:
    return {
        "baseline": PriorProfile(
            name="baseline",
            overrides={"prior_treatment_effect_mean": 0.0},
        ),
        "optimistic": PriorProfile(
            name="optimistic",
            description="Favors lower treatment-harm and faster endpoint recovery.",
            overrides={
                "prior_treatment_effect_mean": -1.0,
            },
        ),
        "pessimistic": PriorProfile(
            name="pessimistic",
            description="Allows broader treatment-harm and slower endpoint recovery.",
            overrides={
                "prior_treatment_effect_mean": 1.0,
            },
        ),
    }


def build_leave_one_participant_out_slices(
    participant_ids: Iterable[int],
) -> list[LeaveClinicalParticipantOut]:
    return [
        LeaveClinicalParticipantOut(excluded_pids=(int(pid),))
        for pid in sorted({int(pid) for pid in participant_ids})
    ]
