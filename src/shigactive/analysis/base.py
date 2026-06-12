from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

from shigactive.workflow import ActionResult, ModelExecutionContext


class ShigActiveModel(ABC):
    """Base interface for executable ShigActive models."""

    name: ClassVar[str]
    settings_key: ClassVar[str]

    def model_settings(self, settings: Any) -> Any:
        return getattr(settings.models, self.settings_key)

    @classmethod
    def model_dir(cls) -> Path:
        module = __import__(cls.__module__, fromlist=["__file__"])
        return Path(module.__file__).resolve().parent

    @classmethod
    def stan_path(cls, filename: str) -> Path:
        return cls.model_dir() / filename

    @staticmethod
    def artifact_paths_from_run(run: Any) -> list[Path]:
        paths: list[Path] = []
        for attr in (
            "netcdf_path",
            "summary_path",
            "diagnose_path",
            "prior_diagnose_path",
        ):
            path = getattr(run, attr, None)
            if path is not None:
                paths.append(path)
        paths.extend(getattr(run, "profile_summary_paths", []))
        return paths

    @abstractmethod
    def fit(self, context: ModelExecutionContext, settings: Any) -> ActionResult:
        """Fit the model and return the action result."""

    def validate(self, context: ModelExecutionContext, settings: Any) -> ActionResult:
        raise NotImplementedError(f"{self.name} does not define validation")
