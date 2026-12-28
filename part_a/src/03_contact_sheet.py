"""Step 3: pictures of the candidate dates, to check the cloud layer .

False colour: red = SWIR, green = NIR, blue = green band. Water looks dark blue or
black, vegetation green, bare soil brown or pink, cloud white or pale.
Magenta outline = SCL cloud, yellow outline = SCL shadow.
Also creates outputs/date_review.csv, where the decision for each date is written.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from config import DATA, OUTPUTS
from grid import aoi_mask

LIMIT = 10  # % cloud in the study area: accepted by the automatic rule
SHOW_UP_TO = 30  # also show these, in case the cloud layer rejected a good image
PER_PAGE, COLS = 10, 5


def false_colour(date, inside):
    with rasterio.open(DATA / "bands" / f"{date}.tif") as src:
        green, nir, swir = (src.read().astype("float32") - 1000) / 10000
    rgb = np.dstack([swir / 0.45, nir / 0.45, green / 0.25]).clip(0, 1)
    rgb[~inside] = 1
    return rgb


def main():
    inside = aoi_mask()
    cloud = pd.read_csv(OUTPUTS / "cloud.csv")
    dates = cloud[cloud.aoi_cloud_pct < SHOW_UP_TO].reset_index(drop=True)
    folder = OUTPUTS / "contact_sheets"
    folder.mkdir(parents=True, exist_ok=True)

    for page, start in enumerate(range(0, len(dates), PER_PAGE), 1):
        fig, axes = plt.subplots(2, COLS, figsize=(18, 11), layout="constrained")
        for ax in axes.flat:
            ax.axis("off")
        for ax, r in zip(axes.flat, dates[start:start + PER_PAGE].itertuples()):
            with rasterio.open(DATA / "scl" / f"{r.date}.tif") as src:
                scl = src.read(1)
            ax.imshow(false_colour(r.date, inside)[::2, ::2], interpolation="nearest")
            for mask, colour in ((np.isin(scl, [8, 9, 10]), "magenta"), (scl == 3, "yellow")):
                mask = (mask & inside)[::2, ::2]
                if mask.any():
                    ax.contour(mask, levels=[0.5], colors=colour, linewidths=0.5)
            kept = r.aoi_cloud_pct < LIMIT
            ax.set_title(f"{r.date}{'' if kept else '  (over limit)'}\n"
                         f"cloud {r.aoi_cloud_pct}%  shadow {r.aoi_shadow_pct}%",
                         fontsize=11, color="black" if kept else "crimson")
        fig.savefig(folder / f"page_{page}.png", dpi=90)
        plt.close(fig)

    review = OUTPUTS / "date_review.csv"
    if not review.exists():  # never overwrite decisions already written
        table = dates[["date", "aoi_cloud_pct", "aoi_shadow_pct"]].copy()
        table["automatic"] = np.where(table.aoi_cloud_pct < LIMIT, "accept", "reject")
        table["decision"] = ""
        table["reason"] = ""
        table.to_csv(review, index=False)
    print(f"{len(dates)} dates on {page} pages, {(dates.aoi_cloud_pct < LIMIT).sum()} under the limit")


if __name__ == "__main__":
    main()
