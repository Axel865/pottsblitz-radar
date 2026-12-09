"""ICON fields from DWD's new open-data layout, regridded to a regular lat/lon grid.

Until December 2026 DWD published ICON-D2 and ICON-EU as bz2 files on a
regular lat/lon grid (``.../icon-d2/grib/<hh>/<var>/..._regular-lat-lon_...``).
That tree is gone (HTTP 404); the data now lives under

    https://opendata.dwd.de/weather/nwp/v1/m/<model>/p/<VAR>/r/<run>/s/PT<hhh>H00M.grib2

as plain GRIB2 on the model's native triangular grid ("unstructured_grid").
The rest of the pipeline works on regular grids (SnowField, wind nodes), so the
native values are looked up by nearest cell centre for every point of the old
regular grid. The cell-centre coordinates come from the static CLAT/CLON fields.
"""
import threading
from datetime import datetime  # noqa: F401  (type hints in callers)

import numpy as np

BASE = "https://opendata.dwd.de/weather/nwp/v1/m/"

# The regular grids DWD used to publish; keeping them means everything
# downstream (edge feathering, bilinear lookup) behaves exactly as before.
TARGET_GRIDS = {
    "icon-d2": {"lat0": 43.18, "lon0": -3.94, "dlat": 0.02, "dlon": 0.02, "ni": 1215, "nj": 746},
    "icon-eu": {"lat0": 29.5, "lon0": -23.5, "dlat": 0.0625, "dlon": 0.0625, "ni": 1377, "nj": 657},
}
# A target point further than this (degrees, great-circle) from the nearest
# native cell centre lies outside the model area -> NaN.
MAX_DIST_DEG = {"icon-d2": 0.06, "icon-eu": 0.15}

_lock = threading.Lock()
_regridders = {}


def run_dir(run_dt):
    """Run directory name, e.g. ``2026-12-09T06%3A00``."""
    return f"{run_dt:%Y-%m-%dT%H}%3A00"


def field_url(model, var, run_dt, step, level_pa=None):
    """URL of one field. ``level_pa`` (Pa) selects an isobaric level of a 3-D variable."""
    path = f"{BASE}{model}/p/{var}/"
    if level_pa is not None:
        path += f"lvt1/100/lv1/{int(level_pa)}/"
    return f"{path}r/{run_dir(run_dt)}/s/PT{step:03d}H00M.grib2"


def _read_values(content):
    import eccodes
    h = eccodes.codes_new_from_message(content)
    try:
        missing = eccodes.codes_get(h, "missingValue")
        vals = eccodes.codes_get_values(h).astype(np.float64)
    finally:
        eccodes.codes_release(h)
    vals[vals == missing] = np.nan
    return vals


def _download(session, url, timeout):
    r = session.get(url, timeout=timeout)
    r.raise_for_status()
    return r.content


def _unit_xyz(lat_deg, lon_deg):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


class _Regridder:
    """Nearest-native-cell lookup for every point of the target grid."""

    def __init__(self, session, model, run_dt):
        from scipy.spatial import cKDTree
        # CLAT/CLON are static, but only exist per run - use the run we need.
        coords = []
        for name in ("CLAT", "CLON"):
            vals = _read_values(_download(session, field_url(model, name, run_dt, 0), 60))
            coords.append(vals)
        clat, clon = coords
        # DWD stores the cell-centre coordinates in radians.
        if np.nanmax(np.abs(clat)) <= np.pi / 2 + 1e-6:
            clat, clon = np.degrees(clat), np.degrees(clon)
        g = TARGET_GRIDS[model]
        lat = g["lat0"] + g["dlat"] * np.arange(g["nj"])
        lon = g["lon0"] + g["dlon"] * np.arange(g["ni"])
        lon_g, lat_g = np.meshgrid(lon, lat)
        tree = cKDTree(_unit_xyz(clat, clon))
        dist, idx = tree.query(_unit_xyz(lat_g.ravel(), lon_g.ravel()), workers=-1)
        # chord length -> angle in degrees
        ang = np.degrees(2 * np.arcsin(np.clip(dist / 2, 0, 1)))
        self.idx = idx.astype(np.int64)
        self.outside = ang > MAX_DIST_DEG[model]
        self.ncells = clat.size
        self.grid = dict(g)

    def apply(self, native):
        if native.size != self.ncells:
            raise ValueError(f"unexpected native field size {native.size} != {self.ncells}")
        out = native[self.idx].astype(np.float32)
        out[self.outside] = np.nan
        g = self.grid
        return out.reshape(g["nj"], g["ni"])


def _regridder(session, model, run_dt):
    with _lock:
        rg = _regridders.get(model)
        if rg is None:
            rg = _Regridder(session, model, run_dt)
            _regridders[model] = rg
        return rg


def fetch_field(session, model, var, run_dt, step, level_pa=None, timeout=60):
    """One ICON field as ``(values[nj, ni] float32 with NaN outside the model
    area, grid dict)`` on the regular grid (rows south -> north)."""
    native = _read_values(_download(session, field_url(model, var, run_dt, step, level_pa), timeout))
    rg = _regridder(session, model, run_dt)
    return rg.apply(native), dict(rg.grid)
