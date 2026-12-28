"""Step 10: the detected flooding drawn over the real (natural colour) image of each date."""
import importlib
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer
import rasterio
from matplotlib.patches import Patch
from pystac_client import Client
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

import method_1_ndwi
import method_4_wiw
from config import COLLECTION, DATA, OUTPUTS, STAC_URL
from grid import BOTTOM, CRS, HEIGHT, LEFT, RIGHT, TOP, WIDTH, aoi_mask
from water import HA_PER_PIXEL, all_dates, hidden_mask

DATES = [("2025-01-30", "First flood"), ("2025-03-31", "Maximum"), ("2025-05-22", "Drying"), ("2025-09-19", "Minimum")]
BLUE, GREEN, CLOUD = "#1f8fff", "#00e0b0", "#ff4fa0"


def download_rgb(date, item):
    """Red, green and blue at 10 m, saved once."""
    path = DATA / "rgb" / f"{date}.tif"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    def band(name):
        href = planetary_computer.sign(item).assets[name].href
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3"), rasterio.open(href) as src:
            return src.read(1, window=from_bounds(LEFT, BOTTOM, RIGHT, TOP, src.transform))

    with ThreadPoolExecutor(3) as pool:
        stack = np.stack(list(pool.map(band, ["B04", "B03", "B02"])))
    if stack.shape != (3, 2 * HEIGHT, 2 * WIDTH):
        raise ValueError(f"unexpected size {stack.shape}")
    partial = path.with_suffix(".part")
    with rasterio.open(partial, "w", driver="GTiff", crs=CRS, transform=from_origin(LEFT, TOP, 10, 10),
                       width=2 * WIDTH, height=2 * HEIGHT, count=3, dtype="uint16", compress="deflate") as dst:
        dst.write(stack.astype("uint16"))
    partial.replace(path)


def natural_colour(date):
    with rasterio.open(DATA / "rgb" / f"{date}.tif") as src:
        reflectance = (src.read().astype("float32") - 1000) / 10000
    return (np.moveaxis(reflectance, 0, 2) / 0.25).clip(0, 1) ** 0.75


def overlay(image, mask, colour, strength):
    """Tint the pixels of a 20 m mask on a 10 m image."""
    big = mask.repeat(2, axis=0).repeat(2, axis=1)
    image[big] = (1 - strength) * image[big] + strength * np.array(matplotlib.colors.to_rgb(colour))


def main():
    ids = pd.read_csv(OUTPUTS / "scenes.csv").set_index("date").item_id
    items = {i.id: i for i in Client.open(STAC_URL).search(collections=[COLLECTION], ids=[ids[d] for d, _ in DATES]).items()}
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda d: download_rgb(d, items[ids[d]]), [d for d, _ in DATES]))

    inside, settings = aoi_mask(), all_dates().set_index("date")
    outside = ~inside.repeat(2, axis=0).repeat(2, axis=1)
    fig, axes = plt.subplots(2, len(DATES), figsize=(17, 13), layout="constrained")
    for (date, name), (top, bottom) in zip(DATES, axes.T):
        real = natural_colour(date)
        real[outside] = 1
        tinted = real.copy()
        row = settings.loc[date]
        hidden = hidden_mask(date, row.cloud_mask, row.level) & inside
        wet = method_4_wiw.water(date) & inside & ~hidden
        open_water = method_1_ndwi.water(date)
        overlay(tinted, wet & open_water, BLUE, 0.55)
        overlay(tinted, wet & ~open_water, GREEN, 0.45)
        overlay(tinted, hidden, CLOUD, 0.6)
        ha = wet.sum() * HA_PER_PIXEL
        top.imshow(real)
        top.set_title(f"{name}: {date}", fontsize=14)
        bottom.imshow(tinted)
        bottom.set_title(f"Flooded: {ha:,.0f} ha ({100 * wet.sum() / inside.sum():.0f} % of the area)", fontsize=13)
        for ax in (top, bottom):
            ax.plot([40, 540], [2 * HEIGHT + 30] * 2, color="black", lw=4, clip_on=False)  # 500 x 10 m
            ax.text(290, 2 * HEIGHT + 85, "5 km", ha="center", va="center", fontsize=10)
            ax.set_ylim(2 * HEIGHT + 110, 0)
            ax.axis("off")
    fig.legend(handles=[Patch(color=BLUE, label="Flooded: open water"), Patch(color=GREEN, label="Flooded: shallow or with plants"),
                        Patch(color=CLOUD, label="Not measured (cloud)")], loc="outside lower center", ncol=3, fontsize=13)
    fig.savefig(OUTPUTS / "flood_overlay.png", dpi=100)
    print("saved", OUTPUTS / "flood_overlay.png")


if __name__ == "__main__":
    main()
