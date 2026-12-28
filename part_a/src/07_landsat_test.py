"""Step 7: choose the threshold with Landsat 8/9 and test it on other dates.

Reference: the water flag in Landsat's own quality layer (QA_PIXEL). It is another
satellite and another algorithm, but still optical, so it is not ground truth: read the
scores as agreement. Only pixels that are clear in both images count.
Matching dates alternate between tuning and test, in time order.
"""
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.warp import reproject

import method_1_ndwi
import method_2_mndwi
from config import AOI, DATA, OUTPUTS, PERIOD, STAC_URL
from grid import CRS, HEIGHT, TRANSFORM, WIDTH, aoi_mask
from water import HA_PER_PIXEL, accepted_dates, cloud_mask

MAX_DAYS = 1
MIN_CLEAR = 0.8  # share of the study area that must be clear in both images
FILL, NOT_CLEAR, WATER = 0b1, 0b11110, 0b10000000  # not clear: cloud, its edge, cirrus, shadow
STEPS = np.round(np.arange(-0.3, 0.61, 0.02), 2)
BLUE, ORANGE, GRID = "#2a78d6", "#eb6834", "#e4e4e4"


def landsat_quality(date, items):
    """Quality layer on our 20 m grid, downloaded once."""
    path = DATA / "landsat" / f"{date}_qa.tif"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        merged = np.full((HEIGHT, WIDTH), FILL, "uint16")
        for item in items:
            href = planetary_computer.sign(item).assets["qa_pixel"].href
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(href) as src:
                part = np.full_like(merged, FILL)
                reproject(rasterio.band(src, 1), part, dst_transform=TRANSFORM, dst_crs=CRS,
                          resampling=Resampling.nearest, dst_nodata=FILL)
            merged = np.where(merged & FILL, part, merged)
        with rasterio.open(path, "w", driver="GTiff", crs=CRS, transform=TRANSFORM, width=WIDTH,
                           height=HEIGHT, count=1, dtype="uint16", compress="deflate") as dst:
            dst.write(merged, 1)
    with rasterio.open(path) as src:
        return src.read(1)


def counts(water, reference):
    return np.array([(water & reference).sum(), (water & ~reference).sum(), (~water & reference).sum()])


def scores(c):
    both, extra, missed = c
    return {"precision": both / max(both + extra, 1), "recall": both / max(both + missed, 1),
            "f1": 2 * both / max(2 * both + extra + missed, 1)}


def main():
    accepted = accepted_dates().set_index("date")
    search = Client.open(STAC_URL).search(collections=["landsat-c2-l2"], intersects=AOI, datetime=PERIOD,
                                          query={"platform": {"in": ["landsat-8", "landsat-9"]}})
    by_day = {}
    for item in search.items():
        by_day.setdefault(item.datetime.date().isoformat(), []).append(item)
    matches = {}
    for date in accepted.index:
        apart = {d: abs((pd.Timestamp(d) - pd.Timestamp(date)).days) for d in by_day}
        best = min(apart, key=apart.get)
        if apart[best] <= MAX_DAYS:
            matches[date] = best
    with ThreadPoolExecutor(8) as pool:
        quality = dict(zip(matches, pool.map(lambda d: landsat_quality(matches[d], by_day[matches[d]]), matches)))

    inside, data = aoi_mask(), {}
    for date, qa in quality.items():
        valid = inside & ~cloud_mask(date, accepted.cloud_mask[date]) & ((qa & (FILL | NOT_CLEAR)) == 0)
        if valid.sum() < MIN_CLEAR * inside.sum():
            print(f"skipped {date}: only {100 * valid.sum() / inside.sum():.0f} % clear in both")
            continue
        ndwi, mndwi = method_1_ndwi.values(date), method_2_mndwi.values(date)
        data[date] = {"NDWI": ndwi[valid], "MNDWI": mndwi[valid], "reference": (qa[valid] & WATER) > 0}
    tuning, test = list(data)[::2], list(data)[1::2]
    print("tuning:", tuning, "\ntest:  ", test)

    # Tuning: the threshold with the best F1 over all tuning pixels together.
    curves = {name: [scores(sum(counts(data[d][name] > t, data[d]["reference"]) for d in tuning))["f1"]
                     for t in STEPS] for name in ("NDWI", "MNDWI")}
    best = {name: float(STEPS[int(np.argmax(f1))]) for name, f1 in curves.items()}
    print("best thresholds:", best, {n: round(max(c), 3) for n, c in curves.items()})
    for name in best:  # does one large flood date decide the result?
        print(" best", name, "per tuning date:", {d: float(STEPS[int(np.argmax(
            [scores(counts(data[d][name] > t, data[d]["reference"]))["f1"] for t in STEPS]))]) for d in tuning})

    methods = [("NDWI", 0.0), ("MNDWI", 0.0), ("MNDWI", best["MNDWI"]), ("NDWI", best["NDWI"])]
    rows = []
    for name, t in methods:
        total = 0
        for d in data:
            c = counts(data[d][name] > t, data[d]["reference"])
            use = "test" if d in test else "tuning"
            total = total + c if use == "test" else total
            rows.append({"method": f"{name} > {t}", "use": use, "date": d, "landsat": matches[d],
                         "water_ha": (c[0] + c[1]) * HA_PER_PIXEL, "landsat_ha": (c[0] + c[2]) * HA_PER_PIXEL, **scores(c)})
        rows.append({"method": f"{name} > {t}", "use": "test", "date": "all test dates", "landsat": "",
                     "water_ha": (total[0] + total[1]) * HA_PER_PIXEL,
                     "landsat_ha": (total[0] + total[2]) * HA_PER_PIXEL, **scores(total)})
    table = pd.DataFrame(rows).round({"water_ha": 0, "landsat_ha": 0, "precision": 3, "recall": 3, "f1": 3})
    table.to_csv(OUTPUTS / "landsat_scores.csv", index=False)
    print(table[table.use == "test"].to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for name, colour in (("NDWI", BLUE), ("MNDWI", ORANGE)):
        ax.plot(STEPS, curves[name], color=colour, lw=2, label=name)
        ax.plot(best[name], max(curves[name]), "o", color=colour, ms=8, mec="white")
        ax.annotate(f"{best[name]:.2f}", (best[name], max(curves[name])), xytext=(0, 7),
                    textcoords="offset points", ha="center")
    ax.set(xlabel="Threshold", ylabel="F1 (agreement with Landsat)", ylim=(0, 1.05))
    ax.set_title("Threshold choice on the tuning dates", loc="left")
    ax.grid(axis="y", color=GRID)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(OUTPUTS / "threshold_choice.png", dpi=110)


if __name__ == "__main__":
    main()
