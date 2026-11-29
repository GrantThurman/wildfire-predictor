"""Shared settings and helper functions for the wildfire-predictor notebooks.

Every notebook imports from here so the region, years, and file paths are
defined in exactly one place.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"            # files you download by hand
INTERIM = ROOT / "data" / "interim"    # files the notebooks create
FIGURES = ROOT / "figures"             # plots (these ARE committed to git)

# Study area: Front Range foothills, (west, south, east, north) in degrees.
STUDY_BBOX = (-105.8, 38.5, -104.6, 41.0)
# Download area: study area plus ~0.2 deg padding, so cells on the edge of the
# study area still have full 9x9 neighborhoods for the CNN.
DOWNLOAD_BBOX = (-106.0, 38.3, -104.4, 41.2)

START_DATE, END_DATE = "1992-01-01", "2020-12-31"

# gridMET variables (short name -> what it is). See climatologylab.org/gridmet.html
GRIDMET_VARS = {
    "tmmx": "max air temperature (K)",
    "tmmn": "min air temperature (K)",
    "rmax": "max relative humidity (%)",
    "rmin": "min relative humidity (%)",
    "vs": "wind speed at 10 m (m/s)",
    "pr": "precipitation (mm)",
    "vpd": "vapor pressure deficit (kPa)",
    "erc": "energy release component (NFDRS fuel model G)",
    "bi": "burning index (NFDRS fuel model G)",
    "fm100": "100-hour dead fuel moisture (%)",
    "fm1000": "1000-hour dead fuel moisture (%)",
}


def ensure_dirs() -> None:
    for d in (RAW, INTERIM, FIGURES, RAW / "fpa_fod", RAW / "dem"):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Weather (gridMET)
# ---------------------------------------------------------------------------

def download_gridmet(out_path: Path = INTERIM / "gridmet.nc") -> xr.Dataset:
    """Download all GRIDMET_VARS for DOWNLOAD_BBOX and save one NetCDF file.

    pygridmet requests the data one year at a time behind the scenes and keeps
    those pieces in data/cache/, so a crash or re-run resumes where it stopped.
    """
    import pygridmet

    # Keep pygridmet's cache inside data/ (ignored by git) instead of ./cache.
    cache = ROOT / "data" / "cache" / "gridmet"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HYRIVER_CACHE_NAME"] = str(cache / "http_cache.sqlite")

    ds = pygridmet.get_bygeom(
        DOWNLOAD_BBOX, (START_DATE, END_DATE), variables=list(GRIDMET_VARS)
    )
    ds = ds[list(GRIDMET_VARS)].astype("float32")
    # Drop rioxarray's bookkeeping variable if present; keep dims (time, lat, lon).
    ds = ds.drop_vars("spatial_ref", errors="ignore").transpose("time", "lat", "lon")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out_path, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
    return ds


# ---------------------------------------------------------------------------
# 2. Master grid
# ---------------------------------------------------------------------------

def make_grid(ds: xr.Dataset) -> xr.Dataset:
    """Build the master grid from the gridMET lat/lon coordinates.

    Returns a Dataset with:
      cell_id  : unique integer per cell (row * n_lon + col)
      in_study : True for cells whose center is inside STUDY_BBOX
    """
    lat, lon = ds["lat"].values, ds["lon"].values
    rows, cols = np.meshgrid(np.arange(lat.size), np.arange(lon.size), indexing="ij")
    cell_id = rows * lon.size + cols
    w, s, e, n = STUDY_BBOX
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    in_study = (lat2d >= s) & (lat2d <= n) & (lon2d >= w) & (lon2d <= e)
    return xr.Dataset(
        {"cell_id": (("lat", "lon"), cell_id.astype("int32")),
         "in_study": (("lat", "lon"), in_study)},
        coords={"lat": lat, "lon": lon},
    )


def nearest_index(coord: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Index of the grid coordinate nearest to each value (works for
    ascending or descending coordinates)."""
    return pd.Index(coord).get_indexer(values, method="nearest")


# ---------------------------------------------------------------------------
# 3. Fire labels (FPA-FOD)
# ---------------------------------------------------------------------------

def find_fpa_fod_file() -> Path:
    files = sorted((RAW / "fpa_fod").rglob("*.gpkg"))
    if not files:
        raise FileNotFoundError(
            f"No .gpkg file found in {RAW / 'fpa_fod'}. Download and unzip FPA-FOD there."
        )
    return files[0]


def load_fires(path: Path | None = None) -> pd.DataFrame:
    """Read FPA-FOD fires inside DOWNLOAD_BBOX for the study years.

    Returns one row per fire with: fod_id, date, lat, lon, fire_size (acres),
    cause (Human / Natural / Missing...), general_cause.
    """
    import pyogrio

    path = path or find_fpa_fod_file()
    layers = pyogrio.list_layers(path)          # array of [name, geometry type]
    layer = layers[0][0]
    cols = set(pyogrio.read_info(path, layer=layer)["fields"])

    def pick(*names):
        for n in names:
            if n in cols:
                return n
        return None

    want = {
        "fod_id": pick("FOD_ID"),
        "year": pick("FIRE_YEAR"),
        "doy": pick("DISCOVERY_DOY"),
        "lat": pick("LATITUDE"),
        "lon": pick("LONGITUDE"),
        "fire_size": pick("FIRE_SIZE"),
        "cause": pick("NWCG_CAUSE_CLASSIFICATION", "STAT_CAUSE_DESCR"),
        "general_cause": pick("NWCG_GENERAL_CAUSE", "STAT_CAUSE_DESCR"),
    }
    missing = [k for k in ("year", "doy", "lat", "lon") if want[k] is None]
    if missing:
        raise KeyError(f"Expected columns not found for {missing}. Columns are: {sorted(cols)}")

    read_cols = sorted({c for c in want.values() if c})
    df = pyogrio.read_dataframe(
        path, layer=layer, columns=read_cols, bbox=DOWNLOAD_BBOX, read_geometry=False
    )
    out = pd.DataFrame({k: df[c].values for k, c in want.items() if c})
    # Date from year + day-of-year (avoids parsing date strings).
    out["date"] = pd.to_datetime(out["year"].astype(int).astype(str), format="%Y") + pd.to_timedelta(
        out["doy"].astype(int) - 1, unit="D"
    )
    w, s, e, n = DOWNLOAD_BBOX
    keep = (
        out["lat"].between(s, n) & out["lon"].between(w, e)
        & (out["date"] >= START_DATE) & (out["date"] <= END_DATE)
    )
    return out.loc[keep].drop(columns=["year", "doy"]).reset_index(drop=True)


def assign_fires_to_grid(fires: pd.DataFrame, grid: xr.Dataset) -> pd.DataFrame:
    """Add row, col, and cell_id columns: the gridMET cell each fire falls in."""
    fires = fires.copy()
    fires["row"] = nearest_index(grid["lat"].values, fires["lat"].values)
    fires["col"] = nearest_index(grid["lon"].values, fires["lon"].values)
    fires["cell_id"] = grid["cell_id"].values[fires["row"], fires["col"]]
    return fires


def make_label_cube(fires: pd.DataFrame, ds: xr.Dataset) -> xr.DataArray:
    """Count of fires discovered in each (day, cell). Label = (count > 0)."""
    times = pd.DatetimeIndex(ds["time"].values)
    t = times.get_indexer(fires["date"])
    ok = t >= 0
    counts = np.zeros((times.size, ds["lat"].size, ds["lon"].size), dtype="int16")
    np.add.at(counts, (t[ok], fires["row"].values[ok], fires["col"].values[ok]), 1)
    return xr.DataArray(
        counts, dims=("time", "lat", "lon"),
        coords={"time": ds["time"], "lat": ds["lat"], "lon": ds["lon"]},
        name="fire_count",
    )


# ---------------------------------------------------------------------------
# 4. Terrain (USGS 3DEP DEM)
# ---------------------------------------------------------------------------

def load_dem_tiles(dem_dir: Path = RAW / "dem"):
    """Open every DEM GeoTIFF, clip to DOWNLOAD_BBOX (+ small margin), and
    stitch them into one 30 m elevation raster (meters)."""
    import rioxarray  # noqa: F401  (registers the .rio accessor)
    from rioxarray.merge import merge_arrays

    files = sorted(dem_dir.glob("*.tif"))
    if not files:
        raise FileNotFoundError(f"No .tif files in {dem_dir}")
    w, s, e, n = DOWNLOAD_BBOX
    m = 0.05
    tiles = []
    for f in files:
        da = xr.open_dataarray(f, engine="rasterio").squeeze("band", drop=True)
        try:
            da = da.rio.clip_box(w - m, s - m, e + m, n + m, crs="EPSG:4326")
        except Exception:  # tile does not overlap the box
            continue
        tiles.append(da)
    dem = merge_arrays(tiles)
    return dem.where(dem != dem.rio.nodata).rio.write_nodata(np.nan)


def terrain_to_grid(dem, grid: xr.Dataset, utm_epsg: int = 26913) -> xr.Dataset:
    """Compute slope at 30 m, then average elevation and slope into each gridMET cell.

    Slope must be computed in meters, so the DEM is first reprojected to UTM
    zone 13N (EPSG:26913), which covers Colorado's Front Range.
    """
    from rasterio.enums import Resampling

    dem_m = dem.rio.reproject(f"EPSG:{utm_epsg}", resolution=30, resampling=Resampling.bilinear)
    z = dem_m.values.astype("float64")
    dy, dx = np.gradient(z, abs(dem_m.rio.resolution()[1]), abs(dem_m.rio.resolution()[0]))
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    slope_da = dem_m.copy(data=slope.astype("float32"))

    template = (
        grid["cell_id"].astype("float32")
        .rio.set_spatial_dims(x_dim="lon", y_dim="lat").rio.write_crs("EPSG:4326")
    )

    def to_grid(da, how):
        out = da.rio.reproject_match(template, resampling=how)
        out = out.rename({"x": "lon", "y": "lat"}) if "x" in out.dims else out
        return out.assign_coords(lat=grid["lat"].values, lon=grid["lon"].values)

    elev_mean = to_grid(dem_m, Resampling.average)
    # Terrain roughness = std of 30 m elevation within the cell: sqrt(E[z^2] - E[z]^2)
    z2 = to_grid(dem_m ** 2, Resampling.average)
    elev_std = np.sqrt(np.maximum(z2 - elev_mean ** 2, 0))
    slope_mean = to_grid(slope_da, Resampling.average)

    out = xr.Dataset(
        {"elevation": elev_mean, "elev_std": elev_std, "slope": slope_mean}
    )
    return out.drop_vars("spatial_ref", errors="ignore").astype("float32")
