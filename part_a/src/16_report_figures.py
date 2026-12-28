"""Step 16: the two figures of the PDF report. Run after steps 8, 9 and 10."""
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

import method_1_ndwi
import method_4_wiw
from config import OUTPUTS, ROOT
from grid import HEIGHT, aoi_mask
from water import HA_PER_PIXEL

step10 = importlib.import_module("10_overlay")
plt.rcParams.update({"font.size": 9})


def maps(folder):
    inside = aoi_mask()
    outside = ~inside.repeat(2, axis=0).repeat(2, axis=1)
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 3.15), layout="constrained")
    for k, (date, name) in enumerate([("2025-03-31", "Maximum, 31 March 2025"), ("2025-09-19", "Minimum, 19 September 2025")]):
        real = step10.natural_colour(date)
        real[outside] = 1
        tinted = real.copy()
        wet, open_water = method_4_wiw.water(date) & inside, method_1_ndwi.water(date)
        step10.overlay(tinted, wet & open_water, step10.BLUE, 0.6)
        step10.overlay(tinted, wet & ~open_water, step10.GREEN, 0.5)
        for ax, image, title in ((axes[2 * k], real, name), (axes[2 * k + 1], tinted, f"Flooded: {wet.sum() * HA_PER_PIXEL:,.0f} ha")):
            ax.imshow(image)
            ax.set_title(title, fontsize=8)
            ax.plot([40, 540], [2 * HEIGHT + 40] * 2, color="black", lw=2, clip_on=False)
            ax.text(580, 2 * HEIGHT + 45, "5 km", va="center", fontsize=7)
            ax.set_ylim(2 * HEIGHT + 90, 0)
            ax.axis("off")
    fig.legend(handles=[Patch(color=step10.BLUE, label="Flooded: open water"), Patch(color=step10.GREEN, label="Flooded: shallow or with plants")],
               loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.savefig(folder / "maps.png", dpi=300)


def curve(folder):
    areas = pd.read_csv(OUTPUTS / "flooded_areas.csv", parse_dates=["date"])
    rain = pd.read_csv(OUTPUTS / "weather.csv", parse_dates=[0])
    rain_column = next(c for c in rain.columns if "rain" in c or "precip" in c)
    fig, (top, ax) = plt.subplots(2, 1, figsize=(7.4, 4.1), sharex=True, layout="constrained", height_ratios=[1, 1.7])
    top.bar(rain.iloc[:, 0], rain[rain_column], width=1, color="#2f4b8a")
    top.set(ylabel="Rain (mm per day)", ylim=(0, 55), yticks=range(0, 51, 10))
    for name, column, colour in (("WIW (main method)", "wiw", "#00b894"), ("NDWI > 0 (simple alternative)", "ndwi", "#257de0")):
        ax.plot(areas.date, areas[f"{column}_filled_ha"], "-o", ms=3, lw=1.5, color=colour, label=name)
    ax.vlines(areas.date, areas.wiw_filled_ha, areas.wiw_filled_ha + areas.wiw_unknown_ha, color="#8a8a8a", lw=1.2, label="Still unknown (cloud)")
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.set(ylabel="Flooded area (ha)", ylim=(0, 23500), xlim=(pd.Timestamp("2024-10-01"), pd.Timestamp("2025-10-01")))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for a in (top, ax):
        a.grid(axis="y", color="#e4e4e4")
        a.set_axisbelow(True)
        a.tick_params(axis="x", labelbottom=True)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "curve.png", dpi=300)


if __name__ == "__main__":
    folder = ROOT / "report"
    folder.mkdir(exist_ok=True)
    maps(folder)
    curve(folder)
