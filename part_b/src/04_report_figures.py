"""Part B, step 4: the two-panel figure of the PDF report (movement over time, and a cut across the valley)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
LORCA = (-1.701, 37.677)  # town centre, approximate


def main():
    points = pd.read_csv(ROOT / "outputs" / "points.csv")  # same order as the CSV
    data = pd.read_csv(ROOT / "data" / "lorca_egms_2020_2025.csv")
    dates = [c for c in data.columns if c.isdigit()]
    time, series = pd.to_datetime(dates), data[dates].to_numpy(float)
    fastest = points.rate.idxmin()
    zone = (points.zone == 1).to_numpy()
    x, y = Transformer.from_crs(4326, 3035, always_xy=True).transform(*LORCA)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    left.fill_between(time, *np.percentile(series[zone], [10, 90], axis=0), color="#9cc5ef", alpha=0.4, lw=0, label="Main zone, middle 80 % of points")
    for name, values, colour in (("Stable points (above -3 mm/yr), median", np.median(series[points.rate > -3], axis=0), "#8a8a8a"),
                                 ("Main zone, median", np.median(series[zone], axis=0), "#1f6fc0"),
                                 ("Fastest point", series[fastest], "#08264d")):
        left.plot(time, values, color=colour, lw=1.8, label=name)
    left.set(ylabel="Vertical movement (mm)", title="(a) Movement since December 2020")
    left.legend(frameon=False, loc="lower left", fontsize=8.5)

    # Cut: straight line from the town centre through the fastest point; points less than 150 m from it.
    direction = np.array([points.easting[fastest] - x, points.northing[fastest] - y])
    direction = direction / np.hypot(*direction)
    along = (points.easting - x) * direction[0] + (points.northing - y) * direction[1]
    aside = (points.easting - x) * direction[1] - (points.northing - y) * direction[0]
    cut = (aside.abs() < 150) & along.between(-4000, 11000)
    right.scatter(along[cut] / 1000, points.rate[cut], s=11, color="#1f6fc0", lw=0)
    right.axhline(-10, color="black", lw=1, ls="--")
    right.annotate("limit, -10", (11, -10), xytext=(0, -11), textcoords="offset points", ha="right", fontsize=9)
    for name, place in (("Lorca", 0), ("fastest point", along[fastest] / 1000)):
        right.axvline(place, color="#8a8a8a", lw=1)
        right.annotate(name, (place, 3.5), xytext=(4, 0), textcoords="offset points", fontsize=9)
    right.set(xlabel="Distance from the town centre (km), north-west to south-east", ylabel="Rate (mm/yr)", ylim=(-66, 9), title="(b) Rate along a cut across the valley")
    for ax in (left, right):
        ax.grid(axis="y", color="#e4e4e4")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "report" / "curves.png", dpi=200)


if __name__ == "__main__":
    main()
