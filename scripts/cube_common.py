"""Shared helpers for the datacube pipeline (scripts/build_datacube.py, scripts/export_tabular.py).

- dask LocalCluster sized from the Slurm allocation,
- git commit of this repository,
- the static sea / coastal masks of the thesis preprocessing (TFM 1-Data_preprocessing.ipynb,
  apply_landmask), rebuilt from GLWD v2,
- the hive partitioning schema needed to read the tabular versions back.
"""

import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

REPO = Path(__file__).resolve().parents[1]
SHARED_ROOT = Path("/media/disk/databases/SWF_harmonised")
TEST_ROOT = Path("/data/users/mvelasco/watermint/harmonised/_test")
DEFAULT_CUBE = SHARED_ROOT / "swf_harmonised_2017-2018_025deg.zarr"

GLWD_NODATA = 255   # glwd_class value outside GLWD v2 (the ocean), as set by scripts/harmonisation.py

# Attributes of the mask variables: they document the rule and its origin.
SEA_MASK_ATTRS = {
    "long_name": "sea mask (True = sea, excluded from the tabular export)",
    "rule": f"glwd_class == {GLWD_NODATA}",
    "comment": ("Reproduces the 'clase not null' filter of the thesis preprocessing (TFM "
                "1-Data_preprocessing.ipynb, apply_landmask / Data filing): there, sea = GLWD v1 'clase' is NaN. "
                f"GLWD v2 has no NaN, so sea = glwd_class == {GLWD_NODATA} (GLWD v2 no data). No numeric threshold."),
}
COASTAL_MASK_ATTRS = {
    "long_name": "coastal mask (True = land cell next to the sea, excluded from the tabular export)",
    "rule": "~sea & binary_dilation(sea, structure=ones((3, 3)))",
    "comment": ("Reproduces the coastal class 34 of the thesis (apply_landmask, filter 'clase != 34'): any non-sea "
                "cell with a sea cell among its 8 neighbours (scipy.ndimage.binary_dilation with a 3x3 structuring "
                "element, border_value 0, no wrap-around in longitude, exactly as the thesis). Differs from the "
                "IGBP-based coastal_mask variable, which also flags land next to inland water."),
}
ARCTIC_NOTE = ("No explicit Arctic mask: LPDR has no retrievals at high northern latitudes, so those cells are "
               "removed by the vsm / fwns validity filters of the tabular export (decision 2026-12-17).")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_commit():
    """Short commit hash of this repository, with '-dirty' if tracked files changed; None if unavailable."""
    try:
        rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def glwd_masks(glwd_class):
    """(sea, coastal) boolean (lat, lon) arrays from GLWD v2 glwd_class, following the thesis apply_landmask."""
    glwd_class = np.asarray(glwd_class)
    sea = glwd_class == GLWD_NODATA
    coastal = ~sea & binary_dilation(sea, structure=np.ones((3, 3), dtype=bool))
    return sea, coastal


def slurm_resources(default_workers=2):
    """(n_workers, memory_limit per worker in bytes or 'auto') from the Slurm environment."""
    n = int(os.environ.get("SLURM_CPUS_PER_TASK", default_workers))
    if "SLURM_MEM_PER_NODE" in os.environ:               # MB
        total = int(os.environ["SLURM_MEM_PER_NODE"]) * 1024 ** 2
    elif "SLURM_MEM_PER_CPU" in os.environ:              # MB, when --mem-per-cpu was used
        total = int(os.environ["SLURM_MEM_PER_CPU"]) * 1024 ** 2 * n
    else:
        return n, "auto"
    # Keep ~15 % of the allocation for the client process (masks, row assembly) and the nanny processes
    return n, int(total * 0.85 / n)


def start_cluster(default_workers=2):
    """Start a dask LocalCluster (one single-threaded process per CPU: netCDF4/HDF5 is not thread-safe)."""
    from dask.distributed import Client, LocalCluster

    n, mem = slurm_resources(default_workers)
    local_dir = os.environ.get("TMPDIR") or "/tmp"
    cluster = LocalCluster(n_workers=n, threads_per_worker=1, processes=True, memory_limit=mem,
                           dashboard_address=None, local_directory=local_dir)
    client = Client(cluster)
    mem_txt = mem if mem == "auto" else f"{mem / 1024 ** 3:.1f} GiB"
    print(f"dask LocalCluster: {n} workers x 1 thread, memory_limit {mem_txt} per worker, spill dir {local_dir}",
          flush=True)
    return client


def tabular_partitioning():
    """pyarrow hive partitioning for tabular/<version>/year=YYYY/month=MM.

    The files also hold a float32 'year' column (as the thesis Parquet files), which clashes with the
    int32 type pyarrow infers for the 'year=' directory key; declaring the key as float32 avoids that.
    Use read_tabular() rather than this directly: metadata.json must be excluded as well.
    """
    import pyarrow as pa
    import pyarrow.dataset as pds

    return pds.partitioning(pa.schema([("year", pa.float32()), ("month", pa.int8())]), flavor="hive")


# Files of a version folder that are not Parquet (pyarrow would try to read them as Parquet)
TABULAR_IGNORE = [".", "_", "metadata.json"]


def read_tabular(version_dir, **kwargs):
    """Read a tabular version as a pandas DataFrame, e.g.
        read_tabular(path, columns=["vsm", "fwns"], filters=[("year", "==", 2017), ("month", "<=", 3)])
    Equivalent without this module:
        pd.read_parquet(path, partitioning=pyarrow.dataset.partitioning(pyarrow.schema(
            [("year", pyarrow.float32()), ("month", pyarrow.int8())]), flavor="hive"),
            ignore_prefixes=[".", "_", "metadata.json"])
    """
    import pandas as pd

    return pd.read_parquet(version_dir, partitioning=tabular_partitioning(), ignore_prefixes=TABULAR_IGNORE,
                           **kwargs)
