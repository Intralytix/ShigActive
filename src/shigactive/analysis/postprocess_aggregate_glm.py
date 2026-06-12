from __future__ import annotations

from pathlib import Path
from typing import Any

import arviz as az
import arviz_plots as azp
import arviz_stats as azs
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import xarray as xr


def _maybe_save_figure(
    fig: Figure,
    *,
    save_dir: Path | None = None,
    save_stem: str | None = None,
) -> None:
    if save_dir is None or not save_stem:
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_dir / f"{save_stem}.svg", format="svg", bbox_inches="tight")
    fig.savefig(save_dir / f"{save_stem}.png", format="png", bbox_inches="tight")
    fig.savefig(
        save_dir / f"{save_stem}.tiff",
        format="tiff",
        dpi=300,
        bbox_inches="tight",
    )


def _clear_plot_axis_titles(fig: Figure) -> None:
    for ax in fig.axes:
        ax.set_title("")


def load_inference_data(netcdf_path: Path) -> Any:
    return az.from_netcdf(netcdf_path, engine="h5netcdf")


def summarize_params(idata: Any, var_names: list[str]) -> Any:
    return pd.DataFrame(az.summary(idata, var_names=var_names))


def _flatten_draws(values: np.ndarray) -> np.ndarray:
    if values.ndim < 2:
        return values
    return values.reshape(-1, *values.shape[2:])


def extract_draws(idata: Any, var_name: str) -> np.ndarray:
    posterior = getattr(idata, "posterior")
    values = posterior[var_name].values
    return _flatten_draws(values)


def plot_trace(idata: Any, var_names: list[str]) -> None:
    pc = azp.plot_trace_dist(
        idata,
        var_names=var_names,
        compact=True,
        backend="matplotlib",
    )
    fig = plt.gcf()
    fig.tight_layout()
    pc.show()
    plt.close("all")


def plot_rank(idata: Any, var_names: list[str]) -> None:
    pc = azp.plot_rank(idata, var_names=var_names, backend="matplotlib")
    fig = plt.gcf()
    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.08,
        top=0.95,
        hspace=0.95,
        wspace=0.35,
    )
    for ax in fig.axes:
        ax.set_title(ax.get_title(), pad=10)
    pc.show()
    plt.close(fig)


def plot_prior_posterior_overlay(idata: Any, var_name: str) -> None:
    pc = azp.plot_prior_posterior(
        idata,
        var_names=[var_name],
        kind="kde",
        backend="matplotlib",
    )
    pc.show()
    plt.close("all")


def _predictive_var_name(group: str, var_name: str) -> str:
    if group in {"posterior_predictive", "prior_predictive"}:
        return f"{var_name}_rep"
    raise ValueError(f"Unsupported group for PPC: {group}")


def _build_ppc_datatree(idata: Any, group: str, var_name: str) -> xr.DataTree:
    predictive_var = _predictive_var_name(group, var_name)
    if group not in idata:
        raise KeyError(f"InferenceData missing required group: {group}")
    group_ds = idata[group].ds
    if predictive_var not in group_ds:
        raise KeyError(f"{group} missing variable: {predictive_var}")
    group_var_ds = group_ds[predictive_var].to_dataset(name=var_name)
    nodes: dict[str, xr.Dataset] = {group: group_var_ds}
    if group == "posterior_predictive":
        observed_ds = idata["observed_data"].ds
        if var_name not in observed_ds:
            raise KeyError(f"observed_data missing variable: {var_name}")
        nodes["observed_data"] = observed_ds[var_name].to_dataset(name=var_name)
    return xr.DataTree.from_dict(nodes)


def _coerce_ppc_discrete(
    dt: xr.DataTree,
    *,
    group: str,
    var_name: str,
) -> xr.DataTree:
    nodes: dict[str, xr.Dataset] = {}
    group_ds = dt[group].ds
    group_vals = np.rint(group_ds[var_name].values).astype(int)
    nodes[group] = group_ds.assign({var_name: (group_ds[var_name].dims, group_vals)})
    if group == "posterior_predictive" and "observed_data" in dt:
        obs_ds = dt["observed_data"].ds
        obs_vals = np.rint(obs_ds[var_name].values).astype(int)
        nodes["observed_data"] = obs_ds.assign(
            {var_name: (obs_ds[var_name].dims, obs_vals)}
        )
    return xr.DataTree.from_dict(nodes)


def _shift_ppc_categories_to_zero(
    dt: xr.DataTree,
    *,
    group: str,
    var_name: str,
) -> xr.DataTree:
    nodes: dict[str, xr.Dataset] = {}
    group_ds = dt[group].ds
    group_vals = np.rint(group_ds[var_name].values).astype(int)

    if group == "posterior_predictive" and "observed_data" in dt:
        obs_ds = dt["observed_data"].ds
        obs_vals = np.rint(obs_ds[var_name].values).astype(int)
        min_val = int(min(np.nanmin(group_vals), np.nanmin(obs_vals)))
        nodes["observed_data"] = obs_ds.assign(
            {var_name: (obs_ds[var_name].dims, obs_vals - min_val)}
        )
    else:
        min_val = int(np.nanmin(group_vals))

    nodes[group] = group_ds.assign(
        {var_name: (group_ds[var_name].dims, group_vals - min_val)}
    )
    return xr.DataTree.from_dict(nodes)


def plot_ppc_triptych(
    *,
    idata: Any,
    var_name: str,
    title: str,
    group: str,
    lod: float | None = None,
) -> None:
    plot_ppc_kinds(
        idata=idata,
        var_name=var_name,
        title=title,
        group=group,
        kinds=["kde", "ecdf", "dot"],
        lod=lod,
        undetected=None,
    )


def plot_ppc_kinds(
    *,
    idata: Any,
    var_name: str,
    title: str,
    group: str,
    kinds: list[str],
    lod: float | None = None,
    undetected: np.ndarray | None = None,
    coords: dict[str, list[int]] | None = None,
    xlim: tuple[float, float] | None = None,
    transform: str | None = None,
) -> None:
    plots = [
        (azp.plot_ppc_dist, {"kind": kind, "visuals": {"remove_axis": False}})
        for kind in kinds
    ]
    dt = _build_ppc_datatree(idata, group, var_name)
    if transform is not None:
        if transform != "log10":
            raise ValueError(f"Unsupported transform for PPC kinds: {transform}")
        group_ds = dt[group].ds
        group_vals = np.log10(np.clip(group_ds[var_name].values, 1e-8, None))
        nodes: dict[str, xr.Dataset] = {
            group: group_ds.assign({var_name: (group_ds[var_name].dims, group_vals)})
        }
        if group == "posterior_predictive" and "observed_data" in dt:
            obs_ds = dt["observed_data"].ds
            obs_vals = np.log10(np.clip(obs_ds[var_name].values, 1e-8, None))
            nodes["observed_data"] = obs_ds.assign(
                {var_name: (obs_ds[var_name].dims, obs_vals)}
            )
        dt = xr.DataTree.from_dict(nodes)
    if coords:
        dt = dt.sel(coords)
    pc = azp.combine_plots(
        dt,
        plots=plots,
        var_names=[var_name],
        group=group,
        expand="column",
        plot_names=kinds,
        backend="matplotlib",
    )
    fig = plt.gcf()
    _clear_plot_axis_titles(fig)
    if lod is not None:
        for ax in fig.axes:
            ax.axvline(lod, color="black", linestyle="--", linewidth=1.2, alpha=0.6)
            ax.text(lod + 0.5, ax.get_ylim()[1] * 0.95, "LOD")
    if undetected is not None and len(undetected) > 0:
        undetected = np.asarray(undetected).reshape(-1)
        for ax in fig.axes:
            ylim = ax.get_ylim()
            y = np.full_like(undetected, ylim[0] + 0.02 * (ylim[1] - ylim[0]))
            ax.scatter(
                undetected,
                y,
                color="#8c564b",
                alpha=0.5,
                s=18,
                marker="|",
            )
    if title:
        fig.suptitle(title)
    if xlim is not None:
        for ax in fig.axes:
            ax.set_xlim(xlim)
    for kind_name, ax in zip(kinds, fig.axes, strict=False):
        if kind_name == "kde":
            ax.set_ylabel("Density")
    fig.tight_layout()
    # _maybe_save_figure(fig, save_dir=save_dir, save_stem=save_stem)

    return fig

def plot_ppc_rootogram(
    *,
    idata: Any,
    var_name: str,
    title: str,
    group: str,
    coords: dict[str, list[int]] | None = None,
    xlim: tuple[float, float] | None = None,
    tail_min_count: int | None = None,
) -> None:
    def _aggregate_tail_values(
        dt_in: xr.DataTree,
        *,
        group_name: str,
        variable_name: str,
        min_count: int,
    ) -> tuple[xr.DataTree, int | None]:
        if min_count <= 0:
            return dt_in, None
        if group_name != "posterior_predictive" or "observed_data" not in dt_in:
            return dt_in, None

        obs_ds = dt_in["observed_data"].ds
        obs_vals = np.rint(obs_ds[variable_name].values).astype(int).reshape(-1)
        obs_vals = obs_vals[np.isfinite(obs_vals)]
        obs_vals = obs_vals[obs_vals >= 0]
        if obs_vals.size == 0:
            return dt_in, None

        max_obs = int(np.nanmax(obs_vals))
        obs_counts = np.bincount(obs_vals, minlength=max_obs + 1)
        cutoff = max_obs
        while cutoff > 0 and obs_counts[cutoff] < min_count:
            cutoff -= 1
        if cutoff >= max_obs:
            return dt_in, None

        overflow_bin = cutoff + 1
        nodes: dict[str, xr.Dataset] = {}
        for node_name in (group_name, "observed_data"):
            ds = dt_in[node_name].ds
            vals = np.rint(ds[variable_name].values).astype(int)
            vals = np.where(vals > cutoff, overflow_bin, vals)
            nodes[node_name] = ds.assign(
                {variable_name: (ds[variable_name].dims, vals)}
            )
        return xr.DataTree.from_dict(nodes), cutoff

    dt = _build_ppc_datatree(idata, group, var_name)
    if coords:
        dt = dt.sel(coords)
    dt = _coerce_ppc_discrete(dt, group=group, var_name=var_name)
    tail_cutoff: int | None = None
    if tail_min_count is not None:
        dt, tail_cutoff = _aggregate_tail_values(
            dt,
            group_name=group,
            variable_name=var_name,
            min_count=int(tail_min_count),
        )
    observed_vals = None
    if group == "posterior_predictive" and "observed_data" in dt:
        observed_vals = dt["observed_data"].ds[var_name].values
    pred_vals = dt[group].ds[var_name].values
    obs_max = int(np.nanmax(observed_vals)) if observed_vals is not None else 0
    pred_q99 = int(np.nanpercentile(pred_vals, 99)) if pred_vals.size else obs_max
    x_max = max(obs_max, pred_q99)
    pc = azp.plot_ppc_rootogram(
        dt,
        var_names=[var_name],
        group=group,
        backend="matplotlib",
    )
    fig = plt.gcf()
    _clear_plot_axis_titles(fig)
    for ax in fig.axes:
        if xlim is None:
            ax.set_xlim(-0.5, x_max + 0.5)
        else:
            ax.set_xlim(xlim)
        if len(fig.axes) >= 1:
            ax.set_ylabel("Density")
        if tail_cutoff is not None:
            tick_values = list(range(0, x_max + 1))
            tick_labels = [str(tick) for tick in tick_values]
            overflow_bin = tail_cutoff + 1
            if overflow_bin <= x_max:
                tick_labels[overflow_bin] = f"{overflow_bin}+"
            ax.tick_params(axis='both', labelsize=10)
            ax.set_xticks(tick_values)
            ax.set_xticklabels(tick_labels)
    if len(fig.axes) >= 1:
        fig.axes[0].set_xlabel("Density")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    # _maybe_save_figure(fig, save_dir=save_dir, save_stem=save_stem)

    return fig

def plot_ppc_pava(
    *,
    idata: Any,
    var_name: str,
    title: str,
    group: str,
    data_type: str = "ordinal",
    coords: dict[str, list[int]] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    dt = _build_ppc_datatree(idata, group, var_name)
    if coords:
        dt = dt.sel(coords)
    dt = _coerce_ppc_discrete(dt, group=group, var_name=var_name)
    dt = _shift_ppc_categories_to_zero(dt, group=group, var_name=var_name)
    pc = azp.plot_ppc_pava(
        dt,
        var_names=[var_name],
        group=group,
        data_type=data_type,
        backend="matplotlib",
    )
    fig = plt.gcf()
    _clear_plot_axis_titles(fig)
    for ax in fig.axes:
        ax.set_ylabel("Density")
    if ylim is not None:
        for ax in fig.axes:
            ax.set_ylim(ylim)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    # _maybe_save_figure(fig, save_dir=save_dir, save_stem=save_stem)

    return fig

def plot_predictive_single(
    *,
    observed: np.ndarray,
    predictive: np.ndarray,
    title: str,
    xlabel: str,
    label: str,
    bins: int = 40,
    xlim: tuple[float, float] | None = None,
) -> None:
    observed = np.asarray(observed).reshape(-1)
    predictive = np.asarray(predictive).reshape(-1)

    fig, ax = plt.subplots(figsize=(7, 4))
    az.plot_dist(
        predictive,
        ax=ax,
        kind="kde",
        plot_kwargs={
            "color": "#4c78a8",
            "linestyle": "-",
            "linewidth": 2.0,
            "label": label,
        },
    )
    rug_y = np.full_like(observed, -0.002, dtype=float)
    ax.scatter(
        observed,
        rug_y,
        color="#54a24b",
        alpha=0.6,
        s=14,
        marker="|",
        label="Observed",
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    if xlim is not None:
        ax.set_xlim(xlim)
    ax.legend(frameon=True)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def plot_predictive_hist(
    *,
    observed: np.ndarray,
    predictive: np.ndarray,
    title: str,
    xlabel: str,
    label: str,
    bins: np.ndarray,
) -> None:
    observed = np.asarray(observed).reshape(-1)
    predictive = np.asarray(predictive).reshape(-1)

    fig, ax = plt.subplots(figsize=(7, 4))
    bin_edges = bins.astype(float)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    width = (bin_edges[1] - bin_edges[0]) * 0.4
    pred_counts, _ = np.histogram(predictive, bins=bin_edges, density=True)
    obs_counts, _ = np.histogram(observed, bins=bin_edges, density=True)
    ax.bar(
        bin_centers - width / 2,
        pred_counts,
        width=width,
        color="#4c78a8",
        alpha=0.8,
        label=label,
    )
    ax.bar(
        bin_centers + width / 2,
        obs_counts,
        width=width,
        color="#54a24b",
        alpha=0.8,
        label="Observed",
    )
    ax.set_xticks(bin_centers)
    ax.set_xticklabels([str(int(val)) for val in bin_centers])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.legend(frameon=True)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def plot_predictive_hist_overlay(
    *,
    observed: np.ndarray,
    predictive: np.ndarray,
    title: str,
    xlabel: str,
    label: str,
    bins: np.ndarray,
    density: bool = False,
    ylim: tuple[float, float] | None = None,
) -> None:
    observed = np.asarray(observed).reshape(-1)
    predictive = np.asarray(predictive).reshape(-1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(
        predictive,
        bins=bins.tolist(),
        density=density,
        alpha=0.45,
        color="#4c78a8",
        label=label,
        edgecolor="white",
    )
    ax.hist(
        observed,
        bins=bins.tolist(),
        density=density,
        alpha=0.35,
        color="#54a24b",
        label="Observed",
        edgecolor="white",
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density" if density else "Count")
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.legend(frameon=True)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def compute_weight_mean_by_pid(summary_data: dict[str, Any]) -> np.ndarray:
    n = int(summary_data["N"])
    counts = np.array(summary_data["stool_loose_count"], dtype=float)
    pid = np.array(summary_data["pid"], dtype=int)
    weight = np.array(summary_data["weight"], dtype=float)
    total_weight = np.zeros(n, dtype=float)
    for p, w in zip(pid, weight):
        total_weight[p - 1] += float(w)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_weight = np.where(counts > 0, total_weight / counts, 0.0)
    return mean_weight


def compute_undetected_counts(summary_data: dict[str, Any]) -> np.ndarray:
    n = int(summary_data["N"])
    undetected = np.array(summary_data.get("undetected_participant", []), dtype=int)
    counts = np.zeros(n, dtype=int)
    for pid in undetected:
        if 1 <= pid <= n:
            counts[pid - 1] += 1
    return counts


def run_diagnose(
    idata: Any,
    *,
    group: str,
    var_names: list[str] | None = None,
) -> tuple[bool, dict]:
    has_errors, diagnostics = azs.diagnose(  # type: ignore[attr-defined]
        idata,
        group=group,
        var_names=var_names,
        ess_threshold = 400,
        show_diagnostics=True,
        return_diagnostics=True,
    )
    return has_errors, diagnostics


def diagnostics_tables(diagnostics: dict) -> dict[str, pd.DataFrame]:
    divergent = diagnostics.get("divergent", {})
    treedepth = diagnostics.get("treedepth", {})
    bfmi = diagnostics.get("bfmi", {})
    ess = diagnostics.get("ess", {})
    rhat = diagnostics.get("rhat", {})

    tables: dict[str, pd.DataFrame] = {
        "divergent": pd.DataFrame(
            [
                {
                    "n_divergent": int(divergent.get("n_divergent", 0)),
                    "pct": float(divergent.get("pct", 0.0)),
                    "total_samples": divergent.get("total_samples"),
                }
            ]
        ),
        "treedepth": pd.DataFrame(
            [
                {
                    "n_max": int(treedepth.get("n_max", 0)),
                    "pct": float(treedepth.get("pct", 0.0)),
                    "total_samples": treedepth.get("total_samples"),
                }
            ]
        ),
        "bfmi": pd.DataFrame(
            [
                {
                    "threshold": bfmi.get("threshold"),
                    "failed_chains": bfmi.get("failed_chains", []),
                }
            ]
        ),
        "ess": pd.DataFrame(
            [
                {
                    "n_bad_params": len(ess.get("bad_params") or []),
                    "threshold_ratio": ess.get("threshold_ratio"),
                    "total_samples": ess.get("total_samples"),
                    "bad_params": ess.get("bad_params") or [],
                }
            ]
        ),
        "rhat": pd.DataFrame(
            [
                {
                    "n_bad_params": len(rhat.get("bad_params") or []),
                    "threshold": rhat.get("threshold"),
                    "bad_params": rhat.get("bad_params") or [],
                }
            ]
        ),
    }
    return {name: table.replace({np.nan: ""}) for name, table in tables.items()}
