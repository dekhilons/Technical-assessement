"""Part B, step 2: map of the sinking rate and displacement over time."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
LIMITS = [-65, -50, -40, -30, -20, -10, -5, 5]
COLOURS = ["#08264d", "#0d4a8a", "#1f6fc0", "#5a9be0", "#9cc5ef", "#f0c987", "#dedbd3"]
LORCA = (-1.701, 37.677)  # town centre, approximate


def main():
    points = pd.read_csv(ROOT / "outputs" / "points.csv")
    data = pd.read_csv(ROOT / "data" / "lorca_egms_2020_2025.csv").set_index("pid")
    dates = [c for c in data.columns if c.isdigit()]
    time = pd.to_datetime(dates)
    series = data.loc[points.pid, dates].to_numpy(float)
    east0, north0 = points.easting.min(), points.northing.min()

    fig, (ax, right) = plt.subplots(1, 2, figsize=(15, 6.6), layout="constrained", width_ratios=[1.35, 1])
    shown = ax.scatter((points.easting - east0) / 1000, (points.northing - north0) / 1000, c=points.rate, s=5, marker="s", lw=0,
                       cmap=ListedColormap(COLOURS), norm=BoundaryNorm(LIMITS, len(COLOURS)))
    fig.colorbar(shown, ax=ax, label="Vertical rate (mm per year, negative = sinking)", ticks=LIMITS, shrink=0.8)
    worst = points.loc[points.rate.idxmin()]
    x, y = Transformer.from_crs(4326, 3035, always_xy=True).transform(*LORCA)
    ring = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85)
    ax.plot((worst.easting - east0) / 1000, (worst.northing - north0) / 1000, "o", ms=11, mfc="none", mec="#d4145a", mew=2)
    ax.annotate(f"fastest: {worst.rate:.0f} mm/yr", ((worst.easting - east0) / 1000, (worst.northing - north0) / 1000),
                xytext=(14, -26), textcoords="offset points", bbox=ring)
    ax.plot((x - east0) / 1000, (y - north0) / 1000, "k*", ms=13, mec="white")
    ax.annotate("Lorca", ((x - east0) / 1000, (y - north0) / 1000), xytext=(-8, 9), textcoords="offset points", ha="right", bbox=ring)
    ax.set(aspect="equal", xlabel="km east", ylabel="km north", title="Sinking rate, December 2020 to November 2025")

    zone = (points.zone == 1).to_numpy()
    lines = [("Points above -3 mm/yr (median)", np.median(series[points.rate > -3], axis=0), "#8a8a8a"),
             ("Main zone (median)", np.median(series[zone], axis=0), "#5a9be0"),
             ("Fastest point", series[points.rate.idxmin()], "#08264d")]
    right.fill_between(time, *np.percentile(series[zone], [10, 90], axis=0), color="#9cc5ef", alpha=0.35, lw=0,
                       label="Main zone, middle 80 % of points")
    for name, values, colour in lines:
        right.plot(time, values, color=colour, lw=2, label=name)
    right.set(ylabel="Vertical displacement since December 2020 (mm)", title="Movement over time")
    right.grid(axis="y", color="#e4e4e4")
    right.spines[["top", "right"]].set_visible(False)
    right.legend(frameon=False, loc="lower left")
    fig.savefig(ROOT / "outputs" / "lorca_subsidence.png", dpi=110)


if __name__ == "__main__":
    main()
