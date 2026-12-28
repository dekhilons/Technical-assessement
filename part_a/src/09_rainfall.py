"""Step 9: compare the flooded area (WIW) with rainfall and evaporation.

Weather: ERA5 daily totals from the Open-Meteo archive
estimate on a grid of about 25 km, not a rain gauge. (ERA5-Land, about 10 km, was the first
choice, but the service returned no values for it in December 2026.) et0 is the evaporation
expected from well-watered grass: a guide to how strongly the weather dries the marsh.
"""
import json
import urllib.parse
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUTS

LAT, LON = 37.015, -6.375  # centre of the study area
START, END = "2024-10-01", "2025-09-30"
STAGES = [("Before the flood", "2024-11-11", "2025-01-15"), ("First flood", "2025-01-15", "2025-01-30"),
          ("Pause", "2025-01-30", "2025-03-01"), ("Main flood", "2025-03-01", "2025-03-31"),
          ("Drying, spring", "2025-03-31", "2025-05-25"), ("Drying, summer", "2025-05-25", "2025-08-03"),
          ("Dry", "2025-08-03", "2025-09-22")]
RAIN, GREEN, BLUE, INK, GRID = "#4a5a78", "#00b894", "#257de0", "#444444", "#e4e4e4"


def weather():
    path = OUTPUTS / "weather.csv"
    if not path.exists():
        query = urllib.parse.urlencode({
            "latitude": LAT, "longitude": LON, "start_date": START, "end_date": END, "models": "era5",
            "daily": "precipitation_sum,et0_fao_evapotranspiration", "timezone": "Europe/Madrid"})
        with urllib.request.urlopen(f"https://archive-api.open-meteo.com/v1/archive?{query}", timeout=60) as reply:
            daily = json.load(reply)["daily"]
        table = pd.DataFrame({"date": daily["time"], "rain_mm": daily["precipitation_sum"],
                              "et0_mm": daily["et0_fao_evapotranspiration"]})
        if table.isna().any().any() or len(table) != 365:
            raise SystemExit(f"Incomplete weather data: {len(table)} days, missing {table.isna().sum().to_dict()}")
        table.to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")


def main():
    days = weather()
    areas = pd.read_csv(OUTPUTS / "flooded_areas.csv", parse_dates=["date"]).set_index("date")
    full, partial = areas[areas.level == "full"], areas[areas.level == "partial"]

    print("Monthly totals (mm):")
    print(days.groupby(days.index.strftime("%Y-%m")).sum().round(0).T.to_string())
    print(f"Year: rain {days.rain_mm.sum():.0f} mm, et0 {days.et0_mm.sum():.0f} mm")
    print("Wettest days:", days.rain_mm.nlargest(6).round(1).rename(lambda d: f"{d:%Y-%m-%d}").to_dict())
    print("Check against EBD-CSIC: March", round(days.rain_mm["2025-03"].sum(), 1), "(station 287.8);",
          "21 January", round(days.rain_mm["2025-01-21"], 1), "(station 40.5)")

    rows = []
    for name, first, last in STAGES:
        between = days[(days.index > first) & (days.index <= last)]
        rows.append({"stage": name, "from": first, "to": last, "days": len(between),
                     "rain_mm": between.rain_mm.sum().round(0), "et0_mm": between.et0_mm.sum().round(0),
                     "wiw_start_ha": full.wiw_filled_ha[first], "wiw_end_ha": full.wiw_filled_ha[last],
                     "change_ha_per_day": round((full.wiw_filled_ha[last] - full.wiw_filled_ha[first]) / len(between))})
    stages = pd.DataFrame(rows)
    stages.to_csv(OUTPUTS / "rainfall_stages.csv", index=False)
    print(stages.to_string(index=False))

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.5, 6.6), sharex=True, layout="constrained",
                                      gridspec_kw={"height_ratios": [1, 2]})
    top.bar(days.index, days.rain_mm, width=1, color=RAIN)
    top.set_ylabel("Rain (mm per day)")
    top.set_title("Rainfall (ERA5) and flooded area (Sentinel-2)", loc="left")
    bottom.errorbar(areas.index, areas.wiw_filled_ha, yerr=[np.zeros(len(areas)), areas.wiw_unknown_ha], fmt="none",
                    ecolor="#8a8a8a", elinewidth=1.6)
    bottom.plot(full.index, full.wiw_filled_ha, color=GREEN, lw=2, marker="o", ms=5, mec="white",
                label="Flooded, including under plants (WIW)")
    bottom.plot(full.index, full.ndwi_filled_ha, color=BLUE, lw=2, marker="o", ms=5, mec="white",
                label="Open water only (NDWI > 0, baseline)")
    bottom.plot(partial.index, partial.wiw_filled_ha, "o", ms=6, mfc="white", mec=GREEN, label="WIW, date with 10-30 % cloud")
    bottom.plot([], [], color="#8a8a8a", lw=1.6, label="Extra area if every unknown pixel were flooded")
    bottom.set(ylabel="Hectares", ylim=(0, 24500))
    bottom.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    bottom.xaxis.set_major_locator(mdates.MonthLocator())
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    bottom.legend(frameon=False, loc="upper right", fontsize=9)
    for ax in (top, bottom):
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(OUTPUTS / "rainfall_and_flooding.png", dpi=120)


if __name__ == "__main__":
    main()
