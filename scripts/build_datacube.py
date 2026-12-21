"""Concatenate the harmonised daily NetCDF files into one Zarr datacube.

No physics is recomputed: the daily files (scripts/harmonisation.py) are only concatenated along
`time`, rechunked and written to Zarr. Every variable and the full global grid are kept, invalid
pixels stay NaN. Two static (lat, lon) boolean masks are added, reproducing the sea and coastal
filters of the thesis preprocessing (see cube_common.SEA_MASK_ATTRS / COASTAL_MASK_ATTRS):
    glwd_sea_mask      True = sea      (thesis: 'clase' is NaN)
    glwd_coastal_mask  True = coastal  (thesis: 'clase' == 34)
There is no Arctic mask: LPDR has no high-latitude retrievals, so the export's vsm/fwns filters
remove those cells (cube_common.ARCTIC_NOTE).

Inputs:  <input-dir>/<YYYY>/swf_harmonised_<YYYYMMDD>_025deg.nc, dims (time=1, pass, lat, lon)
         plus static (lat, lon) land cover. A file without a time coordinate gets one from its name.
Output:  Zarr store with chunks (time, pass=1, lat, lon) = (--chunk-time, 1, --chunk-lat, --chunk-lon),
         zstd compression and consolidated metadata, written as <output>.part and renamed at the end.

Memory stays bounded without the `rechunker` package: the store is initialised once (metadata,
coordinates and static variables), then filled one time slab of --chunk-time days at a time, a
few variables per dask computation (--vars-per-write), with region writes aligned to the Zarr
chunks. One computation holds at most about
    chunk_time x n_pass x vars_per_write x 720 x 1440 x 4 bytes  (30 x 2 x 16 x 4 MB ~ 4 GB).

Usage (on a compute node; see slurm/build_datacube.slurm):
    python -u scripts/build_datacube.py                                   # 2017-2018, shared folder
    python -u scripts/build_datacube.py --start-date 2017-01-01 --end-date 2017-01-31 \
        --output /data/users/mvelasco/watermint/harmonised/_test/swf_harmonised_201701_025deg.zarr --overwrite
"""

import argparse
import json
import logging
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cube_common import (ARCTIC_NOTE, COASTAL_MASK_ATTRS, DEFAULT_CUBE, SEA_MASK_ATTRS,  # noqa: E402
                         SHARED_ROOT, git_commit, glwd_masks, start_cluster, utc_now)

FNAME_RE = re.compile(r"swf_harmonised_(\d{8})_025deg\.nc$")
# Per-day global attributes of the daily files that make no sense for the whole cube
PER_DAY_ATTRS = {"title", "date", "input_files", "missing_inputs", "history"}
# Encoding keys kept from the NetCDF files for time-like variables (so they are stored as in the source)
TIME_ENCODING_KEYS = ("units", "calendar", "dtype", "_FillValue")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", type=Path, default=SHARED_ROOT / "daily",
                   help="folder with the daily files, in <YYYY>/ subfolders or flat (default: %(default)s)")
    p.add_argument("--output", type=Path, default=DEFAULT_CUBE, help="Zarr store to write (default: %(default)s)")
    p.add_argument("--start-date", default="2017-01-01", help="first day, YYYY-MM-DD (default: %(default)s)")
    p.add_argument("--end-date", default="2018-12-31", help="last day, YYYY-MM-DD (default: %(default)s)")
    p.add_argument("--chunk-time", type=int, default=30, help="chunk size along time (default: %(default)s)")
    p.add_argument("--chunk-lat", type=int, default=180, help="chunk size along lat (default: %(default)s)")
    p.add_argument("--chunk-lon", type=int, default=180, help="chunk size along lon (default: %(default)s)")
    p.add_argument("--vars-per-write", type=int, default=16,
                   help="variables computed together per time slab; lower it if workers run out of memory "
                        "(default: %(default)s)")
    p.add_argument("--zstd-level", type=int, default=3, help="zstd compression level (default: %(default)s)")
    p.add_argument("--zarr-format", type=int, choices=(2, 3), default=2,
                   help="Zarr format version; 2 is readable by every Zarr library (default: %(default)s)")
    p.add_argument("--retries", type=int, default=3,
                   help="retries of a failed slab write, e.g. a transient read error (default: %(default)s)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing output store")
    return p.parse_args(argv)


def find_files(input_dir, start, end):
    """Sorted daily files whose date is in [start, end], and the dates without a file."""
    found = {}
    for path in list(input_dir.glob("*/swf_harmonised_*_025deg.nc")) + list(input_dir.glob("swf_harmonised_*_025deg.nc")):
        m = FNAME_RE.search(path.name)
        if not m:
            continue
        day = pd.Timestamp(m.group(1))
        if start <= day <= end:
            if day in found:
                raise SystemExit(f"two files for {day.date()}: {found[day]} and {path}")
            found[day] = path
    days = sorted(found)
    missing = [d for d in pd.date_range(start, end, freq="D") if d not in found]
    return [found[d] for d in days], missing


def ensure_time(ds):
    """open_mfdataset preprocess: add a time coordinate parsed from the file name if the file has none."""
    if "time" in ds.dims:
        return ds
    m = FNAME_RE.search(Path(ds.encoding["source"]).name)
    t = pd.DatetimeIndex([pd.Timestamp(m.group(1))])
    ds = ds.assign_coords(time=t)
    for v in list(ds.data_vars):
        if set(ds[v].dims) != {"lat", "lon"}:               # static land cover keeps (lat, lon)
            ds[v] = ds[v].expand_dims(time=t)
    return ds


def zstd_compression(level, zarr_format):
    """Encoding entry for zstd with the installed zarr-python (2.x or 3.x)."""
    import zarr

    if int(zarr.__version__.split(".")[0]) >= 3:
        if zarr_format == 3:
            from zarr.codecs import ZstdCodec
            return {"compressors": (ZstdCodec(level=level),)}
        import numcodecs
        return {"compressors": (numcodecs.Zstd(level=level),)}
    if zarr_format == 3:
        raise SystemExit("--zarr-format 3 needs zarr-python >= 3")
    import numcodecs
    return {"compressor": numcodecs.Zstd(level=level)}


def build_encoding(ds, chunks, level, zarr_format):
    """Fresh encoding for every variable (the NetCDF encoding, e.g. chunksizes/zlib, is dropped)."""
    comp = zstd_compression(level, zarr_format)
    enc = {}
    for name, var in ds.variables.items():
        old = var.encoding
        var.encoding = {}
        e = {"chunks": tuple(chunks.get(d, var.sizes[d]) for d in var.dims), **comp}
        if np.issubdtype(var.dtype, np.datetime64) or np.issubdtype(var.dtype, np.timedelta64):
            e.update({k: old[k] for k in TIME_ENCODING_KEYS if k in old})
        enc[name] = e
    return enc


def global_attrs(ds, args, files, missing, chunks):
    src = {k: v for k, v in ds.attrs.items() if k not in PER_DAY_ATTRS}
    harm_commit = src.pop("git_commit", None)
    attrs = {
        "title": "SWF harmonised datacube: WindSat + LPDR + land cover on the 0.25 deg WindSat grid",
        **src,
        "source_directory": str(args.input_dir.resolve()),
        "source_files": f"{len(files)} daily files swf_harmonised_<YYYYMMDD>_025deg.nc",
        "time_coverage_start": str(pd.Timestamp(ds.time.values[0]).date()),
        "time_coverage_end": str(pd.Timestamp(ds.time.values[-1]).date()),
        "requested_period": f"{args.start_date}..{args.end_date}",
        "n_days": int(ds.sizes["time"]),
        "missing_dates": ", ".join(str(d.date()) for d in missing) if missing else "none",
        "date_created": utc_now(),
        "git_commit": git_commit() or "unavailable",
        "harmonisation_git_commit": harm_commit or "unavailable",
        "chunking": json.dumps(chunks),
        "compression": f"zstd level {args.zstd_level}",
        "zarr_format": args.zarr_format,
        "masks": "glwd_sea_mask, glwd_coastal_mask (static, True = excluded by the tabular export)",
        "arctic_filter": ARCTIC_NOTE,
        "invalid_pixels": "kept as NaN (nothing dropped)",
        "history": f"{utc_now()} scripts/build_datacube.py (concatenation of the daily files; no physics recomputed)",
    }
    return attrs


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    start, end = pd.Timestamp(args.start_date), pd.Timestamp(args.end_date)
    if end < start:
        raise SystemExit("--end-date is before --start-date")
    out = args.output
    tmp = out.with_name(out.name + ".part")
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    files, missing = find_files(args.input_dir, start, end)
    print(f"{len(files)} daily files in {args.input_dir} for {start.date()}..{end.date()}; "
          f"{len(missing)} missing day(s)", flush=True)
    if missing:
        print("  missing: " + ", ".join(str(d.date()) for d in missing), flush=True)
    if not files:
        raise SystemExit("no input files")

    client = start_cluster()
    # Keep dask's default (p2p) rechunk: array.rechunk.method="tasks" made the test build fail with
    # "NetCDF: Not a valid ID" (job 77796). p2p logs a "Shuffle ... initialized/deactivated" WARNING per
    # variable and slab from the scheduler, which runs in this process: silence that logger only.
    logging.getLogger("distributed.shuffle._scheduler_plugin").setLevel(logging.ERROR)
    try:
        t = time.time()
        ds = xr.open_mfdataset(
            [str(f) for f in files], engine="netcdf4", combine="by_coords", parallel=True,
            preprocess=ensure_time, chunks={},          # on-disk chunks: one (time, pass) field per chunk
            data_vars="minimal", coords="minimal", compat="override", join="exact",
            decode_timedelta=False,                     # ws_local_solar_time stays float hours
        )
        print(f"opened lazily in {time.time() - t:.0f} s: {dict(ds.sizes)}, {len(ds.data_vars)} variables", flush=True)
        if not ds.indexes["time"].is_monotonic_increasing or ds.indexes["time"].has_duplicates:
            raise SystemExit("time coordinate is not strictly increasing")

        # Static variables are tiny: load them, and add the masks
        # (numpy-backed, so to_zarr(compute=False) below writes them with the store skeleton)
        static = [v for v in ds.data_vars if "time" not in ds[v].dims]
        ds = ds.assign({v: ds[v].load() for v in static})
        sea, coastal = glwd_masks(ds["glwd_class"].values)
        ds["glwd_sea_mask"] = (("lat", "lon"), sea, SEA_MASK_ATTRS)
        ds["glwd_coastal_mask"] = (("lat", "lon"), coastal, COASTAL_MASK_ATTRS)
        print(f"masks: {int(sea.sum())} sea cells, {int(coastal.sum())} coastal cells of {sea.size}", flush=True)

        # Rechunk only the time-dependent (dask) variables; static ones get their Zarr chunks via the encoding
        chunks = {"time": args.chunk_time, "pass": 1, "lat": args.chunk_lat, "lon": args.chunk_lon}
        tvars = [v for v in ds.data_vars if "time" in ds[v].dims]
        ds = ds.assign({v: ds[v].chunk({d: chunks[d] for d in ds[v].dims}) for v in tvars})
        ds.attrs = global_attrs(ds, args, files, missing, chunks)
        encoding = build_encoding(ds, chunks, args.zstd_level, args.zarr_format)

        # 1) Store skeleton: metadata, coordinates and static variables (in memory); dask data deferred
        if tmp.exists():
            print(f"removing leftover {tmp}", flush=True)
            shutil.rmtree(tmp)
        tmp.parent.mkdir(parents=True, exist_ok=True)
        ds.to_zarr(tmp, mode="w", compute=False, encoding=encoding, consolidated=False,
                   zarr_format=args.zarr_format)

        # 2) Fill the time-dependent variables, one slab of chunk_time days and a few variables at a time
        n_t = ds.sizes["time"]
        groups = [tvars[i:i + args.vars_per_write] for i in range(0, len(tvars), args.vars_per_write)]
        for i0 in range(0, n_t, args.chunk_time):
            i1 = min(i0 + args.chunk_time, n_t)
            t = time.time()
            slab = ds[tvars].isel(time=slice(i0, i1))
            slab = slab.drop_vars([c for c in slab.coords if "time" not in slab[c].dims])
            for g in groups:
                # consolidated=False: metadata is consolidated once at the end (avoids a warning per write).
                # Direct write (compute=True), as in the successful test 77793: a deferred write computed
                # with dask retries breaks with the p2p rechunk (job 77798, "lost dependencies"). Region
                # writes are idempotent, so a failed write (e.g. a transient read error) is repeated whole.
                for attempt in range(args.retries + 1):
                    try:
                        slab[g].to_zarr(tmp, region={"time": slice(i0, i1)}, consolidated=False)
                        break
                    except Exception as exc:                       # noqa: BLE001
                        if attempt == args.retries:
                            raise
                        print(f"  write of days {i0}..{i1 - 1}, {len(g)} variables failed ({type(exc).__name__}: "
                              f"{exc}); retry {attempt + 1}/{args.retries}", flush=True)
                        time.sleep(10)
            d0, d1 = (pd.Timestamp(ds.time.values[i]).date() for i in (i0, i1 - 1))
            print(f"  wrote days {i0}..{i1 - 1} ({d0}..{d1}) in {time.time() - t:.0f} s", flush=True)
    finally:
        client.close()

    import zarr
    zarr.consolidate_metadata(str(tmp))

    # 3) Publish: swap the finished store into place
    if out.exists():
        old = out.with_name(out.name + ".old")
        if old.exists():
            shutil.rmtree(old)
        out.rename(old)
        tmp.rename(out)
        shutil.rmtree(old)
    else:
        tmp.rename(out)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"done: {out} ({size / 1024 ** 3:.1f} GiB) in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
