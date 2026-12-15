"""Aggregation of MODIS HDF4 tiles to the project's 0.25 deg grid.

Shared by scripts/validation/build_reference_mod44w.py (MOD44W, sinusoidal SIN grid) and
scripts/validation/process_mcdwd.py (MCDWD_L3, whose EOS grid is expected to be lat/lon).

Each pixel is assigned to the 0.25 deg cell (windsat_grid.py) that contains its centre,
computed from the tile's geotransform. An identity or rotated geotransform (GDAL could not
read the georeferencing) is refused.
  - Geographic CRS: the pixel centres are lon/lat already.
  - Projected CRS (sinusoidal): the centres are reprojected to lon/lat with pyproj. PROJ's
    inverse sinusoidal does not reject x outside the valid domain (the tile corners beyond
    +-180 deg): it wraps them to the other side of the globe. Such pixels are detected
    with a round trip lon/lat -> x/y and dropped.
"""

import re

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS, Transformer
from rasterio.windows import Window

from windsat_grid import NLAT, NLON, cell_index

NCELLS = NLAT * NLON
STRIP_ROWS = 600            # rows per read (4800-row 250 m tiles -> 8 strips)
ROUNDTRIP_TOL = 1.0         # m


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def list_subdatasets(path):
    """GDAL subdataset names of an HDF4 file."""
    with rasterio.open(path) as src:
        return list(src.subdatasets)


def find_subdataset(path, sds_name, exact=False, subdatasets=None):
    """GDAL name of the subdataset whose SDS name matches `sds_name`.

    exact=False: the match ignores case, spaces and punctuation ("Water_mask" == "water_mask")
    and is on the last component of the GDAL name, so e.g. "water_mask" does not match
    "water_mask_QA".
    exact=True: the GDAL name must end with ":" + sds_name exactly; sds_name may include the
    EOS grid, e.g. "Grid_Water_Composite:Flood_2Day_250m".
    `subdatasets` (the list from list_subdatasets) avoids reopening the file.
    Raises ValueError listing the available subdatasets if there is no unique match.
    """
    subs = list_subdatasets(path) if subdatasets is None else subdatasets
    if exact:
        hits = [s for s in subs if s.endswith(":" + sds_name)]
    else:
        hits = [s for s in subs if _norm(s.rsplit(":", 1)[-1]) == _norm(sds_name)]
    if len(hits) != 1:
        raise ValueError(f"expected one SDS {sds_name!r}, found {len(hits)}; available subdatasets: {subs}")
    return hits[0]


def check_georef(src):
    """Raise ValueError if the dataset's geotransform is the identity (no georeferencing) or rotated."""
    T = src.transform
    if T.almost_equals(Affine.identity()):
        raise ValueError(f"identity geotransform: GDAL found no georeferencing in {src.name}")
    if T.b != 0 or T.d != 0:
        raise ValueError(f"rotated geotransform not supported: {T}")


def count_tile(subdataset, land_values, water_values, strip_rows=STRIP_ROWS, default_crs=None):
    """Count pixels per 0.25 deg cell for one uint8 tile layer.

    The CRS is the dataset's; `default_crs` is used only if the dataset has none (ValueError
    if neither is set).
    Per cell: n_total (all pixels inside the valid lon/lat domain, any value), n_valid (value in
    land_values or water_values) and n_water (value in water_values). Returns a dict with the
    flat indices of the cells with n_total > 0 ("idx"), the three counts on those cells, the
    histogram of all pixel values ("values", length 256) and the number of pixels outside
    the domain ("n_offmap", of which "n_offmap_valid" valid).
    """
    land_values, water_values = np.asarray(land_values), np.asarray(water_values)
    valid_values = np.concatenate([land_values, water_values])
    n_total = np.zeros(NCELLS, np.int64)
    n_valid = np.zeros(NCELLS, np.int64)
    n_water = np.zeros(NCELLS, np.int64)
    values = np.zeros(256, np.int64)
    n_offmap = n_offmap_valid = 0

    with rasterio.open(subdataset) as src:
        if src.dtypes[0] != "uint8":
            raise ValueError(f"expected uint8, got {src.dtypes[0]}")
        check_georef(src)
        T = src.transform
        crs = src.crs or (CRS.from_user_input(default_crs) if default_crs else None)
        if crs is None:
            raise ValueError(f"no CRS in {subdataset} and no default CRS given")
        geographic = CRS.from_user_input(crs).is_geographic
        if not geographic:
            to_lonlat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
            to_xy = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        x_centres = T.c + (np.arange(src.width) + 0.5) * T.a
        for r0 in range(0, src.height, strip_rows):
            nrows = min(strip_rows, src.height - r0)
            v = src.read(1, window=Window(0, r0, src.width, nrows))
            values += np.bincount(v.ravel(), minlength=256)
            x, y = np.meshgrid(x_centres, T.f + (r0 + np.arange(nrows) + 0.5) * T.e)
            if geographic:
                lon, lat = x, y
                ok = (np.abs(lon) <= 180) & (np.abs(lat) <= 90)
            else:
                lon, lat = to_lonlat.transform(x, y)
                xb, yb = to_xy.transform(lon, lat)
                ok = (np.isfinite(lon) & np.isfinite(lat)
                      & (np.abs(xb - x) < ROUNDTRIP_TOL) & (np.abs(yb - y) < ROUNDTRIP_TOL))
            is_valid = np.isin(v, valid_values)
            n_offmap += int((~ok).sum())
            n_offmap_valid += int((~ok & is_valid).sum())

            idx = cell_index(lon[ok], lat[ok])
            vo = v[ok]
            n_total += np.bincount(idx, minlength=NCELLS)
            n_valid += np.bincount(idx[is_valid[ok]], minlength=NCELLS)
            n_water += np.bincount(idx[np.isin(vo, water_values)], minlength=NCELLS)

    iv = np.flatnonzero(n_total)
    return {"idx": iv, "n_total": n_total[iv], "n_valid": n_valid[iv], "n_water": n_water[iv],
            "values": values, "n_offmap": n_offmap, "n_offmap_valid": n_offmap_valid}
