"""Helpers to explore the raw MODIS water products downloaded by scripts/download_modis.py.

Used by notebooks/02_Raw_satellite_exploration.ipynb (sections 4 and 5). Covers:
  - where the files are (read from slurm/download_modis.slurm) and an inventory of them;
  - HDF4-EOS subdatasets: listing, metadata, reading a layer with its georeference;
  - the value meanings stored in the files (Legend / description attributes);
  - the MODIS sinusoidal tile grid (MOD44W) and the 10 x 10 deg lat/lon tiles (MCDWD_L3);
  - block statistics, mosaics and reprojection used for downsampled maps;
  - per-tile summaries meant to run in a process pool (one tile per task).

Geometry of the MODIS sinusoidal grid (MODLAND): sphere of radius R_SIN, 36 x 18 tiles of
TILE_SIZE metres, 4800 x 4800 pixels of ~231.66 m at "250 m". The inverse projection is
done analytically here (lat = y / R, lon = x / (R cos lat)), so that points outside the
projection domain (|lon| > 180) can be detected instead of being wrapped around the globe.
"""

import functools
import os
import re
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window

from windsat_grid import NLAT, NLON, cell_index

REPO = Path(__file__).resolve().parents[1]
SLURM_FILE = REPO / "slurm" / "download_modis.slurm"

R_SIN = 6371007.181                     # MODIS sinusoidal sphere radius (m)
TILE_SIZE = 2 * np.pi * R_SIN / 36      # 1111950.52 m
X0, Y0 = -np.pi * R_SIN, np.pi * R_SIN / 2
NH, NV = 36, 18                         # tiles in x and y
TILE_PIXELS = 4800                      # 250 m tiles (both products)
SPHERE_LONLAT = "+proj=longlat +R=6371007.181 +no_defs"   # lon/lat on the MODIS sphere

NAME_RE = re.compile(r"^(?P<product>[A-Z0-9_]+)\.A(?P<year>\d{4})(?P<doy>\d{3})\."
                     r"h(?P<h>\d\d)v(?P<v>\d\d)\.(?P<version>\d{3})\.(?P<production>\d+)\.hdf$")
LEGEND_RE = re.compile(r"^\s*(\d+)\s*(?:--|:)\s*(.+?)\s*$", re.M)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def n_workers():
    """Number of worker processes: SLURM_CPUS_PER_TASK, or 1 outside Slurm."""
    return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))


def product_dirs(slurm_file=SLURM_FILE):
    """{product: Path} from the 'PRODUCT) DEST="..."' lines of slurm/download_modis.slurm."""
    found = re.findall(r'^\s*(\w+)\)\s*DEST="([^"]+)"', Path(slurm_file).read_text(), re.M)
    if not found:
        raise ValueError(f"no 'PRODUCT) DEST=...' lines in {slurm_file}")
    return {k: Path(v) for k, v in found}


def parse_name(name):
    """Fields of a MODIS file name (product, year, doy, h, v, tile, date, ...), or None."""
    m = NAME_RE.match(os.path.basename(str(name)))
    if not m:
        return None
    d = m.groupdict()
    for k in ("year", "doy", "h", "v"):
        d[k] = int(d[k])
    d["tile"] = f"h{d['h']:02d}v{d['v']:02d}"
    d["date"] = date(d["year"], 1, 1) + timedelta(days=d["doy"] - 1)
    return d


def inventory(root):
    """DataFrame of the complete .hdf files under <root>/YYYY/DOY/ (.part files are ignored)."""
    rows = []
    for p in sorted(Path(root).glob("*/*/*.hdf")):
        d = parse_name(p.name)
        if d:
            rows.append({**d, "size_mb": p.stat().st_size / 1e6, "path": p})
    cols = ["product", "year", "doy", "date", "tile", "h", "v", "version", "production", "size_mb", "path"]
    return pd.DataFrame(rows, columns=cols)


def partial_files(root):
    """Downloads in progress or interrupted (<name>.part)."""
    return sorted(Path(root).glob("*/*/*.part"))


# ---------------------------------------------------------------------------
# Subdatasets, metadata and reading
# ---------------------------------------------------------------------------
def list_subdatasets(path):
    """DataFrame (grid, layer, gdal_name) of the HDF4-EOS subdatasets of a file.

    GDAL names look like HDF4_EOS:EOS_GRID:"<file>":<grid>:<layer>.
    """
    with rasterio.open(path) as src:
        subs = list(src.subdatasets)
    return pd.DataFrame([{"grid": s.rsplit(":", 2)[-2], "layer": s.rsplit(":", 1)[-1], "gdal_name": s}
                         for s in subs])


def subdataset(path, layer):
    """GDAL name of the subdataset whose layer name is exactly `layer`."""
    subs = list_subdatasets(path)
    hits = subs[subs.layer == layer]
    if len(hits) != 1:
        raise ValueError(f"{layer!r}: {len(hits)} matches in {os.path.basename(str(path))}; "
                         f"layers: {subs.layer.tolist()}")
    return hits.gdal_name.iloc[0]


def global_attributes(path):
    """Global HDF/EOS metadata of the file (GDAL default metadata domain)."""
    with rasterio.open(path) as src:
        return dict(src.tags())


def layer_info(path, layer):
    """Metadata of one layer: data type, dimensions, fill, scale/offset, georeference and attributes.

    Attributes that are also global metadata are left out, so only the layer's own remain.
    """
    glob_tags = global_attributes(path)
    with rasterio.open(subdataset(path, layer)) as src:
        tags = {k: v for k, v in src.tags().items() if glob_tags.get(k) != v}
        tags.update(src.tags(1))
        b = src.bounds
        return {"layer": layer, "dtype": src.dtypes[0], "shape (rows, cols)": src.shape,
                "nodata (GDAL)": src.nodata, "scale": src.scales[0], "offset": src.offsets[0],
                "crs": src.crs, "transform": src.transform, "pixel size": src.res,
                "bounds": (b.left, b.bottom, b.right, b.top), "attributes": tags}


def read_layer(path, layer, window=None, out_shape=None):
    """Read one layer. Returns (array, meta) with meta = crs, transform, bounds, nodata, attributes.

    window: rasterio Window (full resolution part of the tile).
    out_shape: (rows, cols) for a decimated read (nearest neighbour, suitable for classes).
    The transform in meta matches the returned array.
    """
    with rasterio.open(subdataset(path, layer)) as src:
        win = window or Window(0, 0, src.width, src.height)
        arr = src.read(1, window=win, out_shape=out_shape)
        T = src.window_transform(win)
        if out_shape is not None:
            T = T * Affine.scale(win.width / arr.shape[1], win.height / arr.shape[0])
        meta = {"crs": src.crs, "transform": T, "nodata": src.nodata, "attributes": dict(src.tags())}
    h, w = arr.shape
    meta["bounds"] = (T.c, T.f + h * T.e, T.c + w * T.a, T.f)    # (W, S, E, N) in CRS units
    return arr, meta


# ---------------------------------------------------------------------------
# Value meanings
# ---------------------------------------------------------------------------
def parse_legend(text):
    """{value: meaning} from lines like '0 -- land', '1: Water' or '255 : Insufficient data'."""
    return {int(v): m for v, m in LEGEND_RE.findall(text or "")}


def value_meanings(attributes):
    """{value: (meaning, source)} from a layer's Legend/description and _FillValue attributes."""
    out = {}
    for key in ("Legend", "description"):
        for v, m in parse_legend(attributes.get(key)).items():
            out.setdefault(v, (m, f"{key} attribute"))
    fill = attributes.get("_FillValue")
    if fill is not None and fill.strip().lstrip("-").isdigit() and int(fill) not in out:
        out[int(fill)] = ("fill value", "_FillValue attribute")
    return out


def value_table(arr, attributes):
    """Value counts and percentages, with the meaning of each value and where it comes from."""
    meanings = value_meanings(attributes)
    vals, counts = np.unique(arr, return_counts=True)
    rows = [{"value": int(v), "meaning": meanings.get(int(v), ("NOT GIVEN BY THE FILE", "-"))[0],
             "source": meanings.get(int(v), ("", "-"))[1], "pixels": int(c), "%": 100 * c / arr.size}
            for v, c in zip(vals, counts)]
    return pd.DataFrame(rows).set_index("value")


# ---------------------------------------------------------------------------
# Tile grids
# ---------------------------------------------------------------------------
def sin_forward(lon, lat):
    """lon/lat (deg) -> MODIS sinusoidal x/y (m)."""
    lat_r = np.radians(lat)
    return R_SIN * np.radians(lon) * np.cos(lat_r), R_SIN * lat_r


def sin_inverse(x, y):
    """MODIS sinusoidal x/y (m) -> lon/lat (deg); NaN outside the projection domain."""
    lat_r = np.asarray(y, dtype=float) / R_SIN
    with np.errstate(divide="ignore", invalid="ignore"):
        lon_r = np.asarray(x, dtype=float) / (R_SIN * np.cos(lat_r))
    bad = ~(np.abs(lon_r) <= np.pi) | ~(np.abs(lat_r) <= np.pi / 2)
    return np.where(bad, np.nan, np.degrees(lon_r)), np.where(bad, np.nan, np.degrees(lat_r))


def sin_tile_bounds(h, v):
    """(xmin, ymin, xmax, ymax) in metres of sinusoidal tile hXXvYY."""
    xmin, ymax = X0 + h * TILE_SIZE, Y0 - v * TILE_SIZE
    return xmin, ymax - TILE_SIZE, xmin + TILE_SIZE, ymax


def sin_tile_outline_lonlat(h, v, n=50):
    """Outline of a sinusoidal tile in lon/lat (deg), with the parts outside the domain dropped."""
    xmin, ymin, xmax, ymax = sin_tile_bounds(h, v)
    t = np.linspace(0, 1, n)
    x = np.concatenate([xmin + t * (xmax - xmin), np.full(n, xmax), xmax - t * (xmax - xmin), np.full(n, xmin)])
    y = np.concatenate([np.full(n, ymax), ymax - t * (ymax - ymin), np.full(n, ymin), ymin + t * (ymax - ymin)])
    lon, lat = sin_inverse(x, y)
    ok = np.isfinite(lon)
    return lon[ok], lat[ok]


def lll_tile_bounds(h, v):
    """(W, S, E, N) in degrees of the 10 x 10 deg lat/lon tile hXXvYY (MCDWD_L3)."""
    return -180 + 10 * h, 90 - 10 * (v + 1), -180 + 10 * (h + 1), 90 - 10 * v


def lonlat_window(meta, shape, lon_min, lon_max, lat_min, lat_max):
    """Pixel window of a lon/lat box in a tile (geographic or MODIS sinusoidal), or None if outside."""
    if meta["crs"] is not None and meta["crs"].is_geographic:
        xs, ys = np.array([lon_min, lon_max]), np.array([lat_min, lat_max])
    else:
        lon = np.concatenate([np.linspace(lon_min, lon_max, 20)] * 2 + [np.full(20, lon_min), np.full(20, lon_max)])
        lat = np.concatenate([np.full(20, lat_min), np.full(20, lat_max)] + [np.linspace(lat_min, lat_max, 20)] * 2)
        xs, ys = sin_forward(lon, lat)
    inv = ~meta["transform"]
    cols, rows = inv * (np.array([xs.min(), xs.max()]), np.array([ys.max(), ys.min()]))
    c0, c1 = int(np.clip(np.floor(cols.min()), 0, shape[1])), int(np.clip(np.ceil(cols.max()), 0, shape[1]))
    r0, r1 = int(np.clip(np.floor(rows.min()), 0, shape[0])), int(np.clip(np.ceil(rows.max()), 0, shape[0]))
    if c1 - c0 < 2 or r1 - r0 < 2:
        return None
    return Window(c0, r0, c1 - c0, r1 - r0)


def window_extent(meta, win):
    """(left, right, bottom, top) of a pixel window in CRS units, for imshow(extent=...)."""
    T = meta["transform"]
    return (T.c + win.col_off * T.a, T.c + (win.col_off + win.width) * T.a,
            T.f + (win.row_off + win.height) * T.e, T.f + win.row_off * T.e)


# ---------------------------------------------------------------------------
# Block statistics, mosaics and reprojection
# ---------------------------------------------------------------------------
def block_counts(arr, factor, water_values, valid_values):
    """Per-block (factor x factor) counts of water and valid pixels, as uint16 arrays."""
    nr, nc = arr.shape[0] // factor, arr.shape[1] // factor
    a = arr[:nr * factor, :nc * factor]

    def bsum(mask):
        return mask.reshape(nr, factor, nc, factor).sum(axis=(1, 3), dtype=np.uint32).astype(np.uint16)

    return bsum(np.isin(a, water_values)), bsum(np.isin(a, valid_values))


def sin_mosaic_to_lonlat(mosaic, res_deg=0.05, chunk_rows=180):
    """Resample a global sinusoidal mosaic (NV*n x NH*n blocks) to a global lon/lat grid.

    Nearest neighbour lookup of each lon/lat cell centre in the mosaic (no holes at high
    latitudes). Returns (array north -> south, lon centres, lat centres).
    """
    blk = TILE_SIZE / (mosaic.shape[1] // NH)
    lon_c = -180 + res_deg / 2 + res_deg * np.arange(int(round(360 / res_deg)))
    lat_c = 90 - res_deg / 2 - res_deg * np.arange(int(round(180 / res_deg)))
    out = np.full((lat_c.size, lon_c.size), np.nan, np.float32)
    for r0 in range(0, lat_c.size, chunk_rows):
        lon, lat = np.meshgrid(lon_c, lat_c[r0:r0 + chunk_rows])
        x, y = sin_forward(lon, lat)
        col = np.clip(((x - X0) / blk).astype(np.int64), 0, mosaic.shape[1] - 1)
        row = np.clip(((Y0 - y) / blk).astype(np.int64), 0, mosaic.shape[0] - 1)
        out[r0:r0 + chunk_rows] = mosaic[row, col]
    return out, lon_c, lat_c


def reproject_nearest(arr, src_transform, src_crs, dst_shape, dst_transform, dst_crs,
                      src_nodata=None, dst_nodata=255, dst=None):
    """Nearest-neighbour reprojection of a class layer onto a given grid.

    Pass the result of a previous call as `dst` to mosaic several source tiles into one
    grid: only the pixels covered by `arr` are written.
    """
    if dst is None:
        dst = np.full(dst_shape, dst_nodata, arr.dtype)
    reproject(arr, dst, src_transform=src_transform, src_crs=src_crs, src_nodata=src_nodata,
              dst_transform=dst_transform, dst_crs=dst_crs, dst_nodata=dst_nodata,
              resampling=Resampling.nearest, init_dest_nodata=False)
    return dst


def sin_tile_to_025(arr, transform, water_values, valid_values, strip_rows=600):
    """Exploratory 0.25 deg aggregation of one sinusoidal tile on the WindSat grid (windsat_grid.py).

    Each pixel goes to the cell containing its centre. Returns (n_water, n_valid), both
    (NLAT, NLON) with rows south -> north and lon 0..360.
    """
    n_water = np.zeros(NLAT * NLON, np.int64)
    n_valid = np.zeros(NLAT * NLON, np.int64)
    x_c = transform.c + (np.arange(arr.shape[1]) + 0.5) * transform.a
    for r0 in range(0, arr.shape[0], strip_rows):
        v = arr[r0:r0 + strip_rows]
        y_c = transform.f + (r0 + np.arange(v.shape[0]) + 0.5) * transform.e
        lon, lat = sin_inverse(*np.meshgrid(x_c, y_c))
        ok = np.isfinite(lon) & np.isin(v, valid_values)
        idx = cell_index(lon[ok], lat[ok])
        n_valid += np.bincount(idx, minlength=NLAT * NLON)
        n_water += np.bincount(idx[np.isin(v[ok], water_values)], minlength=NLAT * NLON)
    return n_water.reshape(NLAT, NLON), n_valid.reshape(NLAT, NLON)


# ---------------------------------------------------------------------------
# Per-tile workers (run in a process pool; they live here, not in a notebook, so that
# a non-fork pool, e.g. "forkserver", can import them)
# ---------------------------------------------------------------------------
def _quiet(func):
    """Silence rasterio's NotGeoreferencedWarning in a pool worker (the notebook's filter
    does not reach worker processes)."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            return func(*args, **kwargs)
    return wrapper


@_quiet
def mcdwd_tile_maps(path, layers, flood_layers, step=40, cell=120):
    """One MCDWD tile for the global maps of notebook 02.

    Returns (h, v, sub, counts): sub = {layer: every `step`-th pixel}, counts = {flood layer:
    (water pixels (classes 1-3), valid pixels (classes 0-3)) per cell x cell block}. The tile
    is on a 1/480 deg lat/lon grid, so with cell = 120 the blocks are exact 0.25 deg cells.
    """
    d = parse_name(path)
    n = TILE_PIXELS // cell
    sub, counts = {}, {}
    for layer in layers:
        a, _ = read_layer(path, layer)
        sub[layer] = a[step // 2::step, step // 2::step]
        if layer in flood_layers:
            def blk(m):
                return m.reshape(n, cell, n, cell).sum(axis=(1, 3), dtype=np.int32)
            counts[layer] = (blk(np.isin(a, (1, 2, 3))), blk(a <= 3))
    return d["h"], d["v"], sub, counts


@_quiet
def mod44w_tile_maps(path, layers, step=40, water_values=(3, 4, 5), valid_values=(1, 2, 3, 4, 5),
                     count_layer="seven_class"):
    """One MOD44W tile for the global maps of notebook 02.

    Returns (h, v, sub, idx, n_water, n_valid): sub = {layer: every `step`-th pixel}, and the
    0.25 deg cells (flat indices on the WindSat grid, see sin_tile_to_025) that receive pixels
    of the tile, with their water and valid pixel counts in `count_layer`.
    """
    d = parse_name(path)
    sub = {}
    for layer in layers:
        a, meta = read_layer(path, layer)
        sub[layer] = a[step // 2::step, step // 2::step]
        if layer == count_layer:
            nw, nv = sin_tile_to_025(a, meta["transform"], water_values, valid_values)
    idx = np.flatnonzero(nv)
    return d["h"], d["v"], sub, idx, nw.ravel()[idx], nv.ravel()[idx]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_classes(ax, arr, labels, colors, extent=None, title=None, legend=True, unexpected="#ff00ff"):
    """Categorical map: one colour per value present, with a legend 'value meaning'.

    labels / colors: {value: text} / {value: colour}; values without a colour are magenta.
    """
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    present = np.unique(arr).tolist()
    lut = np.zeros(256, np.uint8)
    lut[present] = np.arange(len(present))
    cols = [colors.get(v, unexpected) for v in present]
    im = ax.imshow(lut[arr], cmap=ListedColormap(cols), vmin=-0.5, vmax=len(present) - 0.5,
                   extent=extent, interpolation="nearest")
    if title:
        ax.set_title(title)
    if legend:
        ax.legend(handles=[Patch(color=c, label=f"{v} {labels.get(v, 'NOT GIVEN BY THE FILE')}")
                           for v, c in zip(present, cols)], loc="lower left", fontsize=7, framealpha=0.9)
    return im
