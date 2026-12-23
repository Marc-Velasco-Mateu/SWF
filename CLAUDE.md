# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Research code for soil water / surface soil moisture (SWF = surface water fraction, from WindSat brightness temperatures + LPDR). It builds a harmonised daily 0.25° dataset (2017–2018) and exports tabular versions for ML. Much of the logic is a cleaned-up port of an MSc thesis (TFM_MCD_MarcVelascoMateu); docstrings reference the thesis notebook sections when reproducing its rules.

## Environment and running

- Activate: `source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh && conda activate /home/mvelasco/environments/research` (spec in `environment.yml`).
- Run scripts from the repo root. **Heavy work goes through Slurm; never run it on the login node.** Per user preference, do not `srun`/`sbatch` tests yourself — give the user the commands.
- **Never execute notebooks on the login node** (`nbconvert --execute`, nbclient, ipython on exported code, even tiny smoke tests): the Jupyter kernel always dies there because of the server, not the code. Notebooks run only as Slurm jobs on a compute node: `sbatch slurm/run_notebook.slurm notebooks/<name>.ipynb` (batch) or interactively via `slurm/start_jupyter.sh` (submits/reuses `slurm/jupyter.slurm`, waits, prints the URL for VS Code "Existing Jupyter Server"; `--stop` cancels). Static checks without a kernel (e.g. `ast.parse` of the code cells) are fine.
- `src/swf` is NOT installed in the environment: `scripts/harmonisation.py` inserts `src/` into `sys.path`. Scripts also import each other flatly (`from windsat_grid import ...`, `from cube_common import ...`), so they are run as `python scripts/<x>.py` (scripts/ on the path), not as a package.
- `tests/` and `docs/` are empty; pytest is configured (`testpaths = ["tests"]`) but there are no tests yet.
- Paths: the harmonisation reads `scripts/harmonisation_config.yaml`; the other scripts use command-line options and defaults in the code. Large data stays outside the repo. Notebook outputs are stripped by an nbstripout git filter.

## Pipeline architecture

1. **Download** (`scripts/download_*.py`, `slurm/download_*.slurm`, shared `download_utils.py`; MODIS helpers `modis_io.py`, `modis_sinusoidal.py`): GWP, WindSat, MODIS, LPDR.
   - **GWP is aggregated while downloading**: `scripts/process_gwp.py` (one day per task of `slurm/process_gwp_array.slurm`, `0-729%4`) downloads a day to `GlobalWaterPack/_staging/YYYYMMDD/`, aggregates it to 0.25° with `scripts/gwp_aggregate.py` (exact 120×120 block counts + fractions; `gwp_swf` = water / all land, NaN outside 70° S–70° N), writes `GlobalWaterPack/daily_025deg/YYYY/gwp_swf_YYYYMMDD_025deg.nc`, and deletes the staging folder only after the output passes its checks. Raw 250 m files are kept only for the pilot months (Jan and Jul 2017, `GlobalWaterPack/daily/`); never delete those. `scripts/check_gwp.py` lists days to relaunch. `download_gwp.py` / `download_gwp.slurm` remain for raw-only downloads.
2. **Daily harmonisation**: `scripts/run_harmonisation.py` (one day per Slurm array task, `slurm/harmonisation_array.slurm`; `--count` prints the number of days, array = `0-729` for 2017–2018) calls `scripts/harmonisation.py` (`harmonise_day`), the single implementation also used by `notebooks/02_Harmonisation.ipynb`. All paths/settings live in `scripts/harmonisation_config.yaml` (no paths in Python). Target grid is the RSS WindSat map grid (`windsat_grid.py`, 1440×720, rows south→north). Output: daily compressed NetCDF-4. `scripts/check_harmonisation.py` (`slurm/harmonisation_check.slurm`) validates it. Static land cover lookups (GLWD v2, IGBP, ESA CCI) are in `src/swf/landcover.py`; De Lannoy LUTs are in `src/swf/data/`.
   - Placeholder: the `l2pad` reprojection backend does not exist; `rasterio` (GDAL warp, as the thesis) is used.
3. **Datacube**: `scripts/build_datacube.py` stacks the daily files into one Zarr cube (dask LocalCluster from the Slurm allocation, helpers in `scripts/cube_common.py`, which also rebuilds the sea/coastal masks from GLWD v2).
4. **Tabular export**: `scripts/export_tabular.py` writes versioned hive-partitioned Parquet (`<out-root>/<version>/year=YYYY/month=MM/part-0.parquet` + `metadata.json`), applying the thesis filters. Read back with `cube_common.read_tabular` (plain pandas/pyarrow fails because of the `year` column / `metadata.json`).
5. **Orchestration**: `slurm/submit_pipeline.sh [<version>[:<qa>[:<bits>]] ...] [--test] [--reference <path>]` submits the cube build then export jobs with `--dependency=afterok`; `slurm/submit_export.sh` exports more versions from an existing cube. Shared parsing/checks in `slurm/pipeline_lib.sh`. `--test` = January 2017 only, under `/data/users/mvelasco/watermint/harmonised/_test`.
6. **Validation**: `scripts/validation/` (MOD44W reference, MCDWD) with matching `slurm/validation_*.slurm`.

## Conventions and decisions to respect

- Final products go to `/media/disk/databases/SWF_harmonised`; `/data/users/mvelasco` (limited space) is for personal use: tests, small validations, models, personal documents. Large production data always goes to the shared databases folder. The pipeline aborts rather than overwrite an existing cube/version.
- Datacube filter decisions: no explicit Arctic mask; sea = `glwd_class == 255` (GLWD v2 no-data); default QA = none (`lpdr_qc_ok` is redundant with the vsm/fwns fill filters); `lpdr_quality_flag` / `lpdr_qa_warning` are for filtering/diagnostics only and must never be model features (QA bit 6 derives from water fraction → target leakage). The export keeps only non-sea, non-coastal rows with valid `vsm`, `fwns` and `tbboa_de_lannoy19H`; unlike the thesis, rows are not dropped for NaNs in any other column.
- Water emissivity constant 0.288760 is confirmed.

## Checks (safe on the login node)

- Python syntax: `python -m compileall -q scripts src`
- Slurm syntax: `for f in slurm/*.slurm slurm/*.sh; do bash -n "$f"; done`
- There are no tests yet: say so instead of claiming that a change is tested.

## Gotchas

- `fw` is the 30-day smoothed water fraction and `fwns` the non-smoothed one (LPDR v3.1 guide). Some docstrings still say "snow correction".
- `environment.yml` is incomplete: dask, zarr, pyarrow, rasterio, earthaccess and pyproj are used but not listed.
- Notebooks are `03_Analysis.ipynb` and `04_Training.ipynb`; some comments still use their old names.