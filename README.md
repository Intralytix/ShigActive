# ShigActive

Reproducibility repository for the main `timeseries_glm` analysis, its validation workflows, the `endpoint_cut_model` cut-posterior duration workflows, publication rendering, and regeneration of the bundled rolling endpoint artifacts from cleaned parquet inputs.

This repository starts from cleaned parquet artifacts under `dataset/`. It does not include the raw Excel ingestion workflow.

## Scope

- Publication reports: observed-data overview, statistical methods, and results figures
- Main `timeseries_glm` fit
- `timeseries_glm` validation
- `endpoint_cut_model` cut-posterior fit and validation
- Regeneration of `endpoint_timeseries_60min_{adjud,non}` from cleaned parquet inputs
- Supporting publication models: `aggregate_glm` and `cfu_estimator`

## Model Layout

- Each executable analysis lives under `src/shigactive/analysis/<model_name>/`.
- The analysis package owns its Stan source and model-specific Python logic.
- The primary `model.py` class handles data construction, fitting, validation, inference export, and reporting artifact loading.
- Shared CmdStan mechanics live in `src/shigactive/analysis/stan.py`.

## Requirements

- Unix-like shell
- Python 3.11+
- C/C++ toolchain suitable for CmdStan compilation
- CmdStan installed for `cmdstanpy`
- Quarto installed for report rendering

## Install

From the repository root, the directory that contains `pyproject.toml`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The package uses a standard `src/` layout. After `python -m pip install -e .` the `shigactive` import and CLI entry point work from any current working directory.

Install CmdStan through `cmdstanpy` if it is not already installed:

```bash
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
```

If you already have CmdStan installed in a non-default location, point `cmdstanpy` at it:

```bash
export CMDSTAN=/path/to/cmdstan
python -c "import cmdstanpy; print(cmdstanpy.cmdstan_path())"
```

Check Quarto:

```bash
quarto --version
```

Recommended verification after install (the package must be importable; the smoke tests exercise the documented CLI paths):

```bash
python -m shigactive --help
python -m shigactive regenerate-endpoint-timeseries --variant adjud --output-dir /tmp/shigactive_endpoint_regen
pytest tests/test_cli.py tests/test_config_loading.py tests/test_timeseries_model_validate.py tests/test_timeseries_reporting_catalog.py tests/test_reporting_context_payload.py
```

## Commands

After `python -m pip install -e .` (or `python -m pip install -e ".[dev]"`), the CLI is available from any working directory:

```bash
python -m shigactive fit-timeseries
python -m shigactive validate-timeseries
python -m shigactive fit-endpoint-cut
python -m shigactive validate-endpoint-cut
python -m shigactive fit-aggregate-glm
python -m shigactive fit-cfu-estimator
python -m shigactive regenerate-endpoint-timeseries
python -m shigactive render-publications
python -m shigactive run-all
```


Optional code appendix in the methods report:

```bash
python -m shigactive render-publications --include-code-appendix
python -m shigactive run-all --include-code-appendix
```

To use a non-default config:

```bash
python -m shigactive --config path/to/config.yaml run-all
```

To use a non-default workflow output directory:

```bash
python -m shigactive --outputs-dir /tmp/shigactive_outputs fit-timeseries
python -m shigactive --outputs-dir /tmp/shigactive_outputs run-all
```

Output directory precedence is: CLI `--outputs-dir`, then `study.outputs_dir` in the config, then `./outputs`. Relative output paths are resolved against the current working directory where `python -m shigactive` is invoked.

Regeneration of rolling endpoint artifacts writes to your current working directory (or an explicit `--output-dir`) by default. The canonical `dataset/` directory is treated as immutable input for this artifact and is not overwritten by documented commands:

```bash
python -m shigactive regenerate-endpoint-timeseries --variant adjud --output-dir /tmp/shigactive_endpoint_regen
```

(The old `--write-dataset-artifacts` flag now errors with a clear policy message.)

## Tests

Run the full test suite with:

```bash
pytest tests
```

Recommended subset:

```bash
pytest tests/test_cli.py tests/test_config_loading.py tests/test_timeseries_model_validate.py tests/test_timeseries_reporting_catalog.py tests/test_reporting_context_payload.py
```

## Data and Outputs

- Cleaned inputs live under `dataset/` (the canonical, read-only input for this artifact).
- `endpoint_timeseries_60min_{adjud,non}.parquet` are rolling endpoint artifacts that can be regenerated from the cleaned parquet tables via `regenerate-endpoint-timeseries` (writes to cwd or `--output-dir` by default).
- By default, model outputs go under `./outputs` relative to your current working directory. The location can be changed with global `--outputs-dir` or, if that is omitted, `study.outputs_dir` in the active config.
- Model fit artifacts are written under `<outputs-dir>/stan_results/`.
- Publication render context is written to `<outputs-dir>/reports/reporting_context.json`.
- Publication reports are copied to `<outputs-dir>/reports/publication/` after rendering. Quarto may also leave source-tree render products beside the `.qmd` files for compatibility with direct Quarto workflows:
  - `src/shigactive/reporting/publication/timeseries_glm_observed_data.html`
  - `src/shigactive/reporting/publication/timeseries_glm_methods.html`
  - `src/shigactive/reporting/publication/timeseries_glm_results.html`
- Large fitted artifacts are not stored in the git tree due to size. Create GitHub Release-ready fit artifact archives from a populated `<outputs-dir>/stan_results/` tree with:

```bash
shigactive --outputs-dir /tmp/shigactive_outputs release-archives --output-dir release_dist
```

The command writes model-named archives and adjacent checksum/manifest files, for example:

- `release_dist/timeseries_glm_fits.tar.gz`
- `release_dist/timeseries_glm_fits.tar.gz.sha256`
- `release_dist/timeseries_glm_fits.tar.gz.manifest.json`
- `release_dist/endpoint_cut_model_fits.tar.gz`

Archives contain release-relevant fit artifacts and metadata, including fitted NetCDF files where produced, CmdStan CSV outputs for CSV-only fits, summaries, diagnoses, JSON metadata, and JSON manifests. Paths are preserved relative to the selected outputs directory, such as `stan_results/timeseries_glm/timeseries_glm_fit.nc` or `stan_results/cfu_estimator/cfu_estimator_summary.csv`. Verify and restore an archive with:

```bash
sha256sum -c release_dist/timeseries_glm_fits.tar.gz.sha256
mkdir -p /tmp/shigactive_outputs
tar -xzf release_dist/timeseries_glm_fits.tar.gz -C /tmp/shigactive_outputs
```

Release archives are attached to the project's GitHub Releases page once a release is published. Upload all generated archives, checksums, and manifests to an existing release tag with the GitHub CLI:

```bash
gh release upload <tag> release_dist/*_fits.tar.gz release_dist/*_fits.tar.gz.sha256 release_dist/*_fits.tar.gz.manifest.json
```

If the release does not exist yet, create it first and attach the same files:

```bash
gh release create <tag> release_dist/*_fits.tar.gz release_dist/*_fits.tar.gz.sha256 release_dist/*_fits.tar.gz.manifest.json --title <tag> --notes "ShigActive fit artifact archives"
```
