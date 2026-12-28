"""Part B, step 3: the sinking levels on top of the official Spanish map (IGN), to recognise the town and the roads."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.patches import Patch
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
BACKGROUND = ROOT / "outputs" / "ign_background.png"  # saved, so the map service is only needed once
SERVICE = "https://www.ign.es/wms-inspire/ign-base"
LEVELS = [(-10, -2, "#f0c987", "2 to 10 mm/yr"), (-25, -10, "#5a9be0", "10 to 25 mm/yr"), (-1000, -25, "#08264d", "more than 25 mm/yr")]

LORCA = (-1.701, 37.677)  # town centre, approximate


def download(west, south, east, north):
    """Map image of the area, in the same projection as the points (EPSG:3035), 10 m per pixel."""
    size = {"WIDTH": round((east - west) / 10), "HEIGHT": round((north - south) / 10)}
    # WMS 1.1.1 gives the box as west, south, east, north; version 1.3.0 swaps the axes for this projection.
    answer = requests.get(SERVICE, timeout=60, params={
        "SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetMap", "LAYERS": "IGNBaseTodo-gris", "STYLES": "",
        "SRS": "EPSG:3035", "BBOX": f"{west},{south},{east},{north}", "FORMAT": "image/png", **size})
    answer.raise_for_status()
    if not answer.headers.get("content-type", "").startswith("image/"):
        raise RuntimeError("The map service did not return an image: " + answer.text[:200])
    BACKGROUND.write_bytes(answer.content)


def main():
    points = pd.read_csv(ROOT / "outputs" / "points.csv")
    # Each point is the centre of a 100 m cell, so the area ends 50 m further out.
    west, east = points.easting.min() - 50, points.easting.max() + 50
    south, north = points.northing.min() - 50, points.northing.max() + 50
    if not BACKGROUND.exists():
        download(west, south, east, north)

    row = ((north - points.northing) // 100).astype(int)
    col = ((points.easting - west) // 100).astype(int)
    picture = np.zeros((round((north - south) / 100), round((east - west) / 100), 4))  # red, green, blue, opacity
    for low, high, colour, _ in LEVELS:
        use = (points.rate >= low) & (points.rate < high)
        picture[row[use], col[use]] = matplotlib.colors.to_rgba(colour, 0.55)

    fig, ax = plt.subplots(figsize=(9, 7.4), layout="constrained")
    extent = (0, (east - west) / 1000, 0, (north - south) / 1000)
    ax.imshow(plt.imread(BACKGROUND), extent=extent, cmap="gray")
    ax.imshow(picture, extent=extent, interpolation="nearest")
    x, y = Transformer.from_crs(4326, 3035, always_xy=True).transform(*LORCA)
    ax.plot((x - west) / 1000, (y - south) / 1000, "k*", ms=16, mec="white")
    ax.annotate("Lorca", ((x - west) / 1000, (y - south) / 1000), xytext=(-9, 9), textcoords="offset points", ha="right", fontsize=12,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    ax.set(xlabel="km east", ylabel="km north", title="Where the ground sinks, December 2020 to November 2025")
    ax.legend(handles=[Patch(color=c, alpha=0.55, label=n) for *_, c, n in LEVELS], title="Sinking rate", loc="lower right", framealpha=0.95)
    ax.text(0.005, 0.007, "Background: IGN Base, CC BY 4.0 scne.es", transform=ax.transAxes, fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.8, pad=2))
    fig.savefig(ROOT / "outputs" / "lorca_background_map.png", dpi=150)


if __name__ == "__main__":
    main()
