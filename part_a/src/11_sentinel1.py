"""Step 11: check the flooded area with Sentinel-1 radar, which sees through cloud.

A pixel is flooded if, compared with a dry September image from the same orbit:
  it is darker than a threshold now, it was not before, and it dropped by more than 3 dB.
The threshold is found once, on the most flooded radar date (Otsu), and used on all dates.
A second dry date is a control: any flooding found there is a false alarm.
"""
import importlib
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import median_filter

import method_1_ndwi
import method_2_mndwi
import method_4_wiw
from config import AOI, DATA, OUTPUTS, STAC_URL
from grid import CRS, HEIGHT, TRANSFORM, WIDTH, aoi_mask
from water import HA_PER_PIXEL, all_dates, hidden_mask

landsat_step = importlib.import_module("07_landsat_test")
ORBIT = 154  # descending, about 06:27 UTC; the same orbit always, so the viewing angle is equal
# radar date -> Sentinel-2 date to compare with (None: no clear image, that is the point)
PAIRS = {"2025-01-15": "2025-01-15", "2025-02-08": "2025-02-09", "2025-03-16": None, "2025-03-28": "2025-03-26",
         "2025-06-14": "2025-06-14", "2025-07-14": "2025-07-14", "2025-08-13": "2025-08-13"}
THRESHOLD_DATE, DROP_DB = "2025-03-28", -3


def radar(date, items):
    """VV backscatter in dB on our 20 m grid, with speckle reduced; downloaded once."""
    path = DATA / "sentinel1" / f"{date}_vv.tif"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        merged = np.zeros((HEIGHT, WIDTH), "float32")
        for item in items:
            href = planetary_computer.sign(item).assets["vv"].href
            part = np.zeros_like(merged)
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3"), rasterio.open(href) as src:
                reproject(rasterio.band(src, 1), part, dst_transform=TRANSFORM, dst_crs=CRS,
                          resampling=Resampling.average, src_nodata=src.nodata, dst_nodata=0)
            part[~(part > 0)] = 0
            merged = np.where(merged == 0, part, merged)
        partial = path.with_suffix(".part")
        with rasterio.open(partial, "w", driver="GTiff", crs=CRS, transform=TRANSFORM, width=WIDTH, height=HEIGHT,
                           count=1, dtype="float32", nodata=0, compress="deflate") as dst:
            dst.write(merged, 1)
        partial.replace(path)
        print("saved", path.name, flush=True)
    with rasterio.open(path) as src:
        linear = median_filter(src.read(1), 5)  # 100 m window
    return 10 * np.log10(np.where(linear > 0, linear, np.nan))


def otsu(values):
    counts, edges = np.histogram(values, 256)
    centres = (edges[1:] + edges[:-1]) / 2
    below, total = counts.cumsum(), counts.sum()
    mean_below, mean_all = (counts * centres).cumsum(), (counts * centres).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = (mean_all * below / total - mean_below) ** 2 / (below * (total - below))
    return centres[np.nanargmax(spread)]


def main():
    search = Client.open(STAC_URL).search(collections=["sentinel-1-rtc"], intersects=AOI, datetime="2025-01-14/2025-09-30",
                                          query={"sat:relative_orbit": {"eq": ORBIT}})
    passes = {}
    for item in search.items():
        passes.setdefault(item.datetime.date().isoformat(), []).append(item)
    dry, control = sorted(d for d in passes if d >= "2025-09-01")[:2]
    dates = [*PAIRS, dry, control]
    absent = [d for d in dates if d not in passes]
    if absent:
        raise SystemExit(f"No pass of orbit {ORBIT} on {absent}; available: {sorted(passes)}")
    with ThreadPoolExecutor(4) as pool:
        vv = dict(zip(dates, pool.map(lambda d: radar(d, passes[d]), dates)))

    inside, settings = aoi_mask(), all_dates().set_index("date")
    threshold = otsu(vv[THRESHOLD_DATE][inside & np.isfinite(vv[THRESHOLD_DATE])])
    print(f"dry reference {dry}, dry control {control}, threshold {threshold:.1f} dB")
    rows, maps, totals = [], {}, {}
    for date in [*PAIRS, control]:
        now, before = vv[date], vv[dry]
        seen = inside & np.isfinite(now) & np.isfinite(before)
        flooded = seen & (now < threshold) & (before >= threshold) & (now - before < DROP_DB)
        row = {"radar_date": date, "seen_ha": seen.sum() * HA_PER_PIXEL, "radar_ha": flooded.sum() * HA_PER_PIXEL,
               "sentinel2_date": PAIRS.get(date) or ""}
        if PAIRS.get(date):
            s2 = PAIRS[date]
            valid = seen & ~hidden_mask(s2, settings.cloud_mask[s2], settings.level[s2])
            wet, open_water = method_4_wiw.water(s2) & valid, method_1_ndwi.water(s2) & valid
            score = landsat_step.scores(landsat_step.counts(flooded[valid], wet[valid]))
            plants = wet & ~open_water
            for name, method in (("NDWI", method_1_ndwi), ("MNDWI", method_2_mndwi), ("WIW", method_4_wiw)):
                totals[name] = totals.get(name, 0) + landsat_step.counts(method.water(s2)[valid], flooded[valid])
            row |= {"wiw_ha": wet.sum() * HA_PER_PIXEL, "radar_also_wiw_%": 100 * score["precision"],
                    "wiw_found_%": 100 * score["recall"],
                    "open_water_found_%": 100 * (flooded & open_water).sum() / max(open_water.sum(), 1),
                    "with_plants_found_%": 100 * (flooded & plants).sum() / max(plants.sum(), 1)}
            maps[date] = np.where(~valid, np.nan, np.where(flooded & wet, 1, np.where(wet, 2, np.where(flooded, 3, 0))))
        rows.append(row)
    table = pd.DataFrame(rows).round(0)
    table.to_csv(OUTPUTS / "sentinel1_check.csv", index=False)
    print(table.to_string(index=False))
    # All dates together. precision: our water that radar also sees; recall: radar water that we find.
    methods = pd.DataFrame({name: landsat_step.scores(c) for name, c in totals.items()}).T.round(3)
    methods.to_csv(OUTPUTS / "sentinel1_methods.csv", index_label="method")
    print(methods)

    colours = ["#ece9e2", "#257de0", "#00b894", "#f47230"]
    shown = ["2025-02-08", "2025-03-28", "2025-06-14"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 7.2), layout="constrained")
    for ax, date in zip(axes, shown):
        ax.imshow(maps[date], cmap=ListedColormap(colours), vmin=-0.5, vmax=3.5, interpolation="nearest")
        ax.set_title(f"Radar {date}, Sentinel-2 {PAIRS[date]}")
        ax.axis("off")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(colours, ["Both dry", "Both flooded", "Only WIW", "Only radar"])],
               loc="outside lower center", ncol=4)
    fig.savefig(OUTPUTS / "sentinel1_check.png", dpi=90)


if __name__ == "__main__":
    main()
