"""Reporting package for ShigActive.

Primarily re-exports the timeseries_glm_reporting helpers used by the
publication .qmd files and by the render-publications CLI action.
"""

from shigactive.reporting import timeseries_glm_reporting

__all__ = ["timeseries_glm_reporting"]
