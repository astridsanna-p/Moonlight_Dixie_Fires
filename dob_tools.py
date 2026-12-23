"""
Day-of-burning (DOB) interpolation from MODIS/VIIRS fire detections.

Python translation of Sean Parks' R script (DOB.interpolation.R, 12.20.2023;
terra update by Jared Balik), shared with the author's permission.
For the latest version of the original code, contact the author.

Method (please cite):
    Parks, S.A. 2014. Mapping day-of-burning with coarse-resolution satellite
    fire-detection data. International Journal of Wildland Fire 23:215-223.

Changes from the R version:
    - ACQ_TIME (HHMM) converted correctly: hours + minutes/60 (R divided HHMM by 2400).
    - Duplicate locations: sort by time, keep the earliest (explicit, not file order).
    - Zero distances guarded (R would divide by zero).
    - Detections filtered to the fire's own year, so several years can run at once.
    - Small-region removal uses scipy (labels + nearest-neighbor fill): much faster.

Steps (called one at a time from notebook 03a_day_of_burning):
    1. Read detections and add local time (read_detections, add_local_time).
    2. Keep detections near the perimeter, in the fire year, no duplicate locations
       (select_detections).
    3. Interpolate DOB with the WMD method: 5 nearest detections, weighted by
       distance and by deviation from their mean (make_grid, interpolate_wmd).
    4. Replace same-day patches <= 25 ha with the DOB of the nearest larger patch
       (remove_small_regions).
    5. Save (write_raster).

Keep this file in the project root, next to the notebooks.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy import ndimage
from scipy.spatial import cKDTree


# =============================================================================
# 1. Read detections
# =============================================================================

def read_detections(paths):
    """Read FIRMS archive files (CSV or shapefile, MODIS and VIIRS) into one
    GeoDataFrame in lon/lat, with standard upper-case column names."""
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
        frames.append(gdf[["LATITUDE", "LONGITUDE", "ACQ_DATE", "ACQ_TIME",
                           "SATELLITE", "INSTRUMENT", "geometry"]])
    return pd.concat(frames, ignore_index=True)


def add_local_time(det, utc_offset_hours):
    """Add year, day of year and local decimal Julian date-time (loc_JDT).

    FIRMS times are UTC in HHMM format (e.g. 930 = 09:30). loc_JDT is
    day of year + time of day as a fraction of a day, shifted to local time:
    e.g. day 217 at 14:24 local = 217.6.
    """
    det = det.copy()
    date = pd.to_datetime(det["ACQ_DATE"])
    hhmm = det["ACQ_TIME"].astype(int).astype(str).str.zfill(4)      # 930 -> "0930"
    hours = hhmm.str[:2].astype(int) + hhmm.str[2:].astype(int) / 60
    det["year"] = date.dt.year
    det["doy"] = date.dt.dayofyear
    det["loc_JDT"] = (det["doy"] + hours / 24 + utc_offset_hours / 24).round(2)
    return det


# =============================================================================
# 2. Select detections for one fire
# =============================================================================

def select_detections(fire_geom, fire_year, det, buffer_m, min_doy, max_doy):
    """Detections within buffer_m of the perimeter, in the fire year and the
    valid day-of-year window, with duplicate locations removed (earliest kept).
    fire_geom and det must be in the same projected CRS (meters)."""
    buffer = fire_geom.buffer(buffer_m)
    sel = det[(det["year"] == fire_year) & det.geometry.intersects(buffer)]
    sel = sel[(sel["loc_JDT"] > min_doy) & (sel["loc_JDT"] < max_doy)]
    # The same location detected more than once: keep the earliest detection
    sel = sel.sort_values("loc_JDT").drop_duplicates(subset=["LATITUDE", "LONGITUDE"], keep="first")
    return sel.reset_index(drop=True)


# =============================================================================
# 3. Interpolate day of burning (WMD)
# =============================================================================

def make_grid(geom, pixel_size):
    """Grid aligned to pixel_size covering the perimeter (as in the R script).
    Returns a True/False mask of pixels inside the perimeter, and the grid's transform."""
    ps = pixel_size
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
    """Weighted by Mean and Distance (WMD) of the 5 nearest detections (Parks 2014).

    For each pixel: the 5 nearest detections are weighted by 1 / ((|DOB - mean DOB| + 1) * distance),
    so close detections and detections that agree with their neighbors count more.
    The weighted DOB is then snapped to the closest of the 5 detections' days,
    so every pixel gets a day that was actually observed.
    Returns an int16 grid of day of year, 0 = outside the perimeter."""
    rows, cols = np.nonzero(inside)
    xs, ys = rasterio.transform.xy(transform, rows, cols)          # pixel centers
    pix_xy = np.column_stack([xs, ys])
    det_xy = np.column_stack([det.geometry.x, det.geometry.y])

    dist, idx = cKDTree(det_xy).query(pix_xy, k=5)                 # 5 nearest detections per pixel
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
# 4. Remove small regions
# =============================================================================

def remove_small_regions(grid, inside, pixel_size, small_region_ha):
    """Replace same-day patches <= small_region_ha with the DOB of the nearest larger patch.
    Isolated small patches are usually interpolation noise, not real fire progression."""
    max_pixels = int(np.ceil(small_region_ha * 10_000 / pixel_size**2))   # 25 ha at 30 m = 278 pixels
    eight = np.ones((3, 3), dtype=bool)                                    # 8-connectivity (diagonals count)
    small = np.zeros(grid.shape, dtype=bool)

    for day in np.unique(grid[inside]):
        labels, _ = ndimage.label(grid == day, structure=eight)            # patches of this day
        sizes = np.bincount(labels.ravel())
        small_ids = np.nonzero(sizes <= max_pixels)[0]
        small_ids = small_ids[small_ids != 0]
        small |= np.isin(labels, small_ids)

    keep = inside & ~small
    if not keep.any():
        return grid
    # For every pixel, the row/column of the nearest pixel that is kept
    _, (ri, ci) = ndimage.distance_transform_edt(~keep, return_indices=True)
    out = grid.copy()
    out[small] = grid[ri[small], ci[small]]
    return out


# =============================================================================
# 5. Save
# =============================================================================

def write_raster(path, grid, transform, crs):
    """Save a day-of-year grid as a compressed int16 GeoTIFF, 0 = NoData."""
    with rasterio.open(
        path, "w", driver="GTiff", height=grid.shape[0], width=grid.shape[1], count=1,
        dtype="int16", crs=crs, transform=transform, nodata=0, compress="lzw",
    ) as dst:
        dst.write(grid, 1)
