"""The project's 0.25 deg grid: the RSS WindSat daily TB map grid.

1440 x 720 cells, cell centres at longitude 0.125 .. 359.875 deg E and latitude
-89.875 .. 89.875 deg N, rows stored south -> north (as in the WindSat NetCDF files).
The grid is checked against the WindSat files, and other layers are aligned to it, in
notebooks/01_Data_download.ipynb (section 6.3, land cover) and
notebooks/02_Raw_satellite_exploration.ipynb (section 5.4, MOD44W 0.25 deg preview).
"""

import numpy as np

RES = 0.25
NLAT, NLON = 720, 1440
LAT = -90 + RES / 2 + RES * np.arange(NLAT)     # -89.875 .. 89.875 (south -> north)
LON = RES / 2 + RES * np.arange(NLON)           # 0.125 .. 359.875


def cell_index(lon, lat):
    """Flat cell index (row * NLON + col) on the grid for points in degrees.

    Longitudes may be in -180..180 or 0..360. Points on the edges (lat = 90, lon = 360)
    are put in the last row/column.
    """
    lon = np.mod(lon, 360.0)
    row = np.clip(np.floor((lat + 90.0) / RES).astype(np.int64), 0, NLAT - 1)
    col = np.clip(np.floor(lon / RES).astype(np.int64), 0, NLON - 1)
    return row * NLON + col
