"""
Day-of-burning (DOB) interpolation from MODIS/VIIRS fire detections.

Python translation of Sean Parks' R script (DOB.interpolation.R, 12.20.2023;
terra update by Jared Balik). Original header: PLEASE DO NOT REDISTRIBUTE.
Get the latest code directly from the author. Keep this file private.

Method (please cite):
    Parks, S.A. 2014. Mapping day-of-burning with coarse-resolution satellite
    fire-detection data. International Journal of Wildland Fire 23:215-223.

Changes from the R version:
    - ACQ_TIME (HHMM) converted correctly: hours + minutes/60 (R divided HHMM by 2400).
    - Duplicate locations: sort by time, keep the earliest (explicit, not file order).
    - Zero distances guarded (R would divide by zero).
    - Detections filtered to each fire's own year, so several years can run at once.
    - Small-region removal uses scipy (labels + nearest-neighbor fill): much faster.

Stages:
    1. Select detections within a buffer of each perimeter; drop duplicate locations.
    2. Interpolate DOB with the WMD method (5 nearest detections, weighted by
       distance and by deviation from their mean).
    3. Replace patches <= 25 ha with the DOB of the nearest larger patch.
"""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy import ndimage
from scipy.spatial import cKDTree

# =============================================================================
# SETTINGS: edit these
# =============================================================================

PERIMETERS = "Moonlight_Dixie_Fires/data/study_area_merged.gpkg"   # fire perimeters (any format geopandas reads)
FIRE_ID_FIELD = "Event_ID"                 # unique fire ID column
YEAR_FIELD = "year"                        # fire year column
FIRE_IDS = None                            # list of IDs to run, or None for all

# FIRMS archive downloads (CSV or shapefile), MODIS and VIIRS, any number of files
DETECTIONS = [
    "Moonlight_Dixie_Fires/data/firms/modis_2021_United_States.csv",
    "Moonlight_Dixie_Fires/data/firms/viirs-jpss1_2021_United_States.csv",
]

OUT_DIR = "Moonlight_Dixie_Fires/data/outputs/dob"

PIXEL_SIZE = 30            # output resolution, meters
CRS = "EPSG:5070"          # NAD83 CONUS Albers (same as the R script's projection)
UTC_OFFSET_HOURS = -8      # local standard time: Pacific = -8, Mountain = -7
BUFFER_M = 750             # keep detections within this distance of the perimeter
MIN_DOY, MAX_DOY = 100, 330  # valid day-of-year window (excludes e.g. pile burning)
MIN_DETECTIONS = 10        # skip fires with fewer detections
SMALL_REGION_HA = 25       # patches this size or smaller are replaced

# =============================================================================
# STAGE 1: select fire detections
# =============================================================================


def read_detections(paths):
    """Read FIRMS files into one GeoDataFrame with standard upper-case columns."""
    frames = []
    for p in paths:
        if str(p).lower().endswith(".csv"):
            df = pd.read_csv(p)
            df.columns = df.columns.str.upper()
            gdf = gpd.GeoDataFrame(
                df, geometry=gpd.points_from_xy(df["LONGITUDE"], df["LATITUDE"]), crs="EPSG:4326"
            )
        else:
            gdf = gpd.read_file(p)
            gdf.columns = [c.upper() if c != "geometry" else c for c in gdf.columns]
            gdf = gdf.set_geometry("geometry").to_crs("EPSG:4326")
        frames.append(gdf[["LATITUDE", "LONGITUDE", "ACQ_DATE", "ACQ_TIME", "SATELLITE", "INSTRUMENT", "geometry"]])
    return pd.concat(frames, ignore_index=True)


def add_local_time(det):
    """Add day of year and local decimal Julian date-time (loc_JDT)."""
    det = det.copy()
    date = pd.to_datetime(det["ACQ_DATE"])
    hhmm = det["ACQ_TIME"].astype(int).astype(str).str.zfill(4)   # 930 -> "0930"
    hours = hhmm.str[:2].astype(int) + hhmm.str[2:].astype(int) / 60
    det["year"] = date.dt.year
    det["doy"] = date.dt.dayofyear
    det["loc_JDT"] = (det["doy"] + hours / 24 + UTC_OFFSET_HOURS / 24).round(2)
    return det


def select_detections(fire, det):
    """Detections for one fire: within buffer, right year and window, no duplicate locations."""
    buffer = fire.geometry.buffer(BUFFER_M)                    # a single shapely polygon
    sel = det[(det["year"] == fire["fire_year"]) & det.geometry.intersects(buffer)]
    sel = sel[(sel["loc_JDT"] > MIN_DOY) & (sel["loc_JDT"] < MAX_DOY)]
    # Same location detected more than once: keep the earliest
    sel = sel.sort_values("loc_JDT").drop_duplicates(subset=["LATITUDE", "LONGITUDE"], keep="first")
    return sel.reset_index(drop=True)


# =============================================================================
# STAGE 2: interpolate day of burning (WMD)
# =============================================================================


def make_grid(geom):
    """Grid aligned to PIXEL_SIZE covering the perimeter (as in the R script)."""
    ps = PIXEL_SIZE
    minx, miny, maxx, maxy = geom.bounds
    xmin = round(minx / ps) * ps - ps / 2
    xmax = round(maxx / ps) * ps + ps / 2
    ymin = round(miny / ps) * ps - ps / 2
    ymax = round(maxy / ps) * ps + ps / 2
    ncol = int(round((xmax - xmin) / ps))
    nrow = int(round((ymax - ymin) / ps))
    transform = from_origin(xmin, ymax, ps, ps)
    inside = rasterize([(geom, 1)], out_shape=(nrow, ncol), transform=transform, fill=0).astype(bool)
    return inside, transform


def interpolate_wmd(inside, transform, det):
    """Weighted by Mean and Distance of the 5 nearest detections (Parks 2014)."""
    rows, cols = np.nonzero(inside)
    xs, ys = rasterio.transform.xy(transform, rows, cols)          # pixel centers
    pix_xy = np.column_stack([xs, ys])
    det_xy = np.column_stack([det.geometry.x, det.geometry.y])

    dist, idx = cKDTree(det_xy).query(pix_xy, k=5)                 # 5 nearest per pixel
    dist = np.maximum(dist, 1.0)                                   # avoid division by zero
    dob = det["loc_JDT"].to_numpy()[idx]                           # shape (pixels, 5)

    mean = dob.mean(axis=1, keepdims=True)
    w = 1 / ((np.abs(dob - mean) + 1) * dist)
    w = w / w.sum(axis=1, keepdims=True)
    wmd = np.trunc((w * dob).sum(axis=1))

    # Snap to the closest of the 5 neighbors' days, so the result is an observed date
    days = np.trunc(dob)
    pick = np.abs(days - wmd[:, None]).argmin(axis=1)
    est = days[np.arange(len(days)), pick]

    grid = np.zeros(inside.shape, dtype=np.int16)                  # 0 = no data
    grid[rows, cols] = est.astype(np.int16)
    return grid


# =============================================================================
# STAGE 3: remove small regions
# =============================================================================


def remove_small_regions(grid, inside):
    """Replace same-day patches <= SMALL_REGION_HA with the nearest larger patch's DOB."""
    max_pixels = int(np.ceil(SMALL_REGION_HA * 10_000 / PIXEL_SIZE**2))   # 25 ha at 30 m = 278
    eight = np.ones((3, 3), dtype=bool)                                    # 8-connectivity
    small = np.zeros(grid.shape, dtype=bool)

    for day in np.unique(grid[inside]):
        labels, _ = ndimage.label(grid == day, structure=eight)
        sizes = np.bincount(labels.ravel())
        small_ids = np.nonzero(sizes <= max_pixels)[0]
        small_ids = small_ids[small_ids != 0]
        small |= np.isin(labels, small_ids)

    keep = inside & ~small
    if not keep.any():
        return grid
    # For every pixel, indices of the nearest "keep" pixel
    _, (ri, ci) = ndimage.distance_transform_edt(~keep, return_indices=True)
    out = grid.copy()
    out[small] = grid[ri[small], ci[small]]
    return out


# =============================================================================
# Helpers and main loop
# =============================================================================


def write_raster(path, grid, transform):
    with rasterio.open(
        path, "w", driver="GTiff", height=grid.shape[0], width=grid.shape[1], count=1,
        dtype="int16", crs=CRS, transform=transform, nodata=0, compress="lzw",
    ) as dst:
        dst.write(grid, 1)


def quicklook(path, grid, title):
    data = np.where(grid == 0, np.nan, grid)
    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(data, cmap="viridis")
    fig.colorbar(im, ax=ax, label="Day of year", shrink=0.7)
    ax.set_title(title)
    ax.set_axis_off()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def run():
    out_dir = Path(OUT_DIR)
    perims = gpd.read_file(PERIMETERS).to_crs(CRS)
    perims["fire_year"] = perims[YEAR_FIELD].astype(int)
    if FIRE_IDS is not None:
        perims = perims[perims[FIRE_ID_FIELD].isin(FIRE_IDS)]

    det = add_local_time(read_detections(DETECTIONS)).to_crs(CRS)

    for _, fire in perims.iterrows():
        fid = str(fire[FIRE_ID_FIELD])
        sel = select_detections(fire, det)
        print(f"{fid}: {len(sel)} detections")
        if len(sel) < MIN_DETECTIONS:
            print("  too few detections, skipped")
            continue

        fdir = out_dir / fid
        fdir.mkdir(parents=True, exist_ok=True)
        sel.drop(columns=["year"]).to_file(fdir / f"{fid}_hotspots.gpkg")

        inside, transform = make_grid(fire.geometry)
        dob_tmp = interpolate_wmd(inside, transform, sel)
        write_raster(fdir / "dob_tmp.tif", dob_tmp, transform)

        dob = remove_small_regions(dob_tmp, inside)
        write_raster(fdir / "dob.tif", dob, transform)
        quicklook(fdir / "dob.png", dob, f"{fid}\nday of burning, regions <= {SMALL_REGION_HA} ha removed")

        days = dob[inside]
        print(f"  DOB range: {days.min()}-{days.max()}, {len(np.unique(days))} distinct days")


if __name__ == "__main__":
    run()
