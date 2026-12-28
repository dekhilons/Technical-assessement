"""Step 2: save the study area of every image on the common 20 m grid.

1. data/scl/<date>.tif    scene classification (cloud, shadow, ...), all dates
2. data/bands/<date>.tif  green, NIR and SWIR, dates with cloud <= MAX_CLOUD

Band values are stored as delivered. Reflectance = (value - 1000) / 10000.
Files already saved are skipped, so the script can be stopped and restarted.
Use --scl-only to stop after part 1.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import planetary_computer
import rasterio
from pystac_client import Client
from rasterio.windows import from_bounds

from config import COLLECTION, DATA, OUTPUTS, STAC_URL
from grid import BOTTOM, CRS, HEIGHT, LEFT, PIXEL, RIGHT, TOP, TRANSFORM, WIDTH, aoi_mask

BANDS = ["B03", "B8A", "B11"]  # green, NIR, SWIR
CLOUD_CLASSES = [8, 9, 10]  
MAX_CLOUD = 80  
WORKERS = 8
GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="30",
            GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1")


def read_band(item, band):
    with rasterio.open(item.assets[band].href) as src:
        if src.crs.to_epsg() != 32629:
            raise ValueError(f"unexpected projection {src.crs}")
        data = src.read(1, window=from_bounds(LEFT, BOTTOM, RIGHT, TOP, src.transform))
        factor = round(PIXEL / src.res[0])
    # A window past the tile edge comes back smaller; never stretch it to fit.
    if data.shape != (HEIGHT * factor, WIDTH * factor):
        raise ValueError(f"{band}: unexpected size {data.shape}")
    if factor == 1:
        return data
    blocks = data.reshape(HEIGHT, factor, WIDTH, factor)
    mean = np.rint(blocks.mean(axis=(1, 3)))
    return np.where((blocks == 0).any(axis=(1, 3)), 0, mean)  # 0 = no data


def save(item, bands, dtype, path):
    for attempt in range(3):
        try:
            with rasterio.Env(**GDAL):
                signed = planetary_computer.sign(item)
                stack = np.stack([read_band(signed, b) for b in bands]).astype(dtype)
            break
        except rasterio.errors.RasterioError:
            if attempt == 2:
                raise
            time.sleep(2)
    # Write to a temporary name first, so a stopped run never leaves a broken file.
    partial = path.with_suffix(".part")
    with rasterio.open(partial, "w", driver="GTiff", crs=CRS, transform=TRANSFORM,
                       width=WIDTH, height=HEIGHT, count=len(bands), dtype=dtype,
                       nodata=0, compress="deflate") as dst:
        dst.write(stack)
        dst.descriptions = bands
    partial.replace(path)


def save_all(items, dates, bands, dtype, folder):
    folder.mkdir(parents=True, exist_ok=True)
    todo = [d for d in dates if not (folder / f"{d}.tif").exists()]
    print(f"{folder.name}: {len(dates)} dates, {len(todo)} to download", flush=True)
    failed = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(save, items[d], bands, dtype, folder / f"{d}.tif"): d for d in todo}
        for n, job in enumerate(as_completed(jobs), 1):
            if job.exception():
                failed += 1
                print("FAILED", jobs[job], job.exception(), flush=True)
            if n % 10 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    if failed:
        raise SystemExit(f"{failed} failed: run the script again to retry them")


def main():
    scenes = pd.read_csv(OUTPUTS / "scenes.csv")
    search = Client.open(STAC_URL).search(collections=[COLLECTION], ids=scenes.item_id.tolist())
    found = {i.id: i for i in search.items()}
    items = {r.date: found[r.item_id] for r in scenes.itertuples()}

    save_all(items, scenes.date.tolist(), ["SCL"], "uint8", DATA / "scl")

    inside, rows = aoi_mask(), []
    for r in scenes.itertuples():
        with rasterio.open(DATA / "scl" / f"{r.date}.tif") as src:
            scl = src.read(1)[inside]
        rows.append({"date": r.date, "tile_cloud_pct": r.tile_cloud_pct,
                     "aoi_cloud_pct": round(100 * np.isin(scl, CLOUD_CLASSES).mean(), 1),
                     "aoi_shadow_pct": round(100 * (scl == 3).mean(), 1),
                     "aoi_nodata_pct": round(100 * (scl == 0).mean(), 2)})
    cloud = pd.DataFrame(rows)
    cloud.to_csv(OUTPUTS / "cloud.csv", index=False)
    print(f"Study area: {inside.sum()} pixels = {inside.sum() * PIXEL**2 / 1e4:.0f} ha")
    print("Dates with empty pixels in the area:", (cloud.aoi_nodata_pct > 0).sum())
    print(cloud.groupby(cloud.date.str[:7]).aoi_cloud_pct.agg(
        images="size", under_5=lambda c: (c < 5).sum(), under_20=lambda c: (c < 20).sum(),
        to_80=lambda c: (c <= MAX_CLOUD).sum()).to_string(), flush=True)

    if "--scl-only" not in sys.argv:
        # Clearest dates first, so the most useful images arrive early.
        wanted = cloud[cloud.aoi_cloud_pct <= MAX_CLOUD].sort_values("aoi_cloud_pct")
        save_all(items, wanted.date.tolist(), BANDS, "uint16", DATA / "bands")
        print("Done")


if __name__ == "__main__":
    main()
