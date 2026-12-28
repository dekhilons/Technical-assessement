"""Part B, step 1: how fast each point moves, where the sinking zones are, and how the rate changes.

Input: part_b/data/lorca_egms_2020_2025.csv (EGMS L3 Ortho, vertical, mm; negative = down).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.ndimage import binary_closing, label

ROOT = Path(__file__).resolve().parents[1]
CELL = 100  # m: EGMS Ortho gives one point per 100 m cell, so one point = 1 ha (EPSG:3035 keeps areas)
SINKING = -10  # mm/yr
MIN_ZONE = 25  # points


def design(years):
    """Offset, trend and a yearly cycle."""
    return np.column_stack([np.ones_like(years), years, np.sin(2 * np.pi * years), np.cos(2 * np.pi * years)])


def fit(years, series):
    """Trend (mm/yr), its standard error, yearly cycle size and leftover noise, per point."""
    a = design(years)
    coef, *_ = np.linalg.lstsq(a, series.T, rcond=None)
    left = series.T - a @ coef
    noise = np.sqrt((left**2).sum(axis=0) / (len(years) - a.shape[1]))
    # Neighbouring dates have similar errors, so there are fewer independent dates than 304.
    r = np.clip((left[1:] * left[:-1]).sum(axis=0) / (left**2).sum(axis=0), 0, 0.99)
    error = noise * np.sqrt(np.linalg.inv(a.T @ a)[1, 1]) * np.sqrt((1 + r) / (1 - r))
    return coef[1], error, 2 * np.hypot(coef[2], coef[3]), noise


def join(sinking, row, col):
    """Zone number of each sinking point (0 = not sinking): sinking cells that touch, closing single-cell holes."""
    grid = np.zeros((row.max() + 3, col.max() + 3), bool)
    grid[row + 1, col + 1] = sinking
    names, _ = label(binary_closing(grid, np.ones((3, 3))), np.ones((3, 3)))
    return np.where(sinking, names[row + 1, col + 1], 0)


def main():
    data = pd.read_csv(ROOT / "data" / "lorca_egms_2020_2025.csv")
    dates = [c for c in data.columns if c.isdigit()]
    series = data[dates].to_numpy(float)
    time = pd.to_datetime(pd.Series(dates))
    years = ((time - time[0]).dt.days / 365.25).to_numpy()

    points = data[["pid", "easting", "northing", "height_ortho"]].copy()
    points["lon"], points["lat"] = Transformer.from_crs(3035, 4326, always_xy=True).transform(data.easting, data.northing)
    points["rate"], points["rate_error"], points["season"], points["noise"] = fit(years, series)
    points["total_mm"] = series[:, -1] - series[:, 0]
    points["simple_rate"] = points.total_mm / years[-1]  # simple alternative: last minus first
    for start in range(5):  # trend of each full year from December to December
        use = (years >= start) & (years < start + 1)
        t = years[use] - years[use].mean()
        points[f"year{start + 1}"] = (series[:, use] - series[:, use].mean(axis=1, keepdims=True)) @ t / (t @ t)

    print(f"{len(points)} points, {years[-1]:.2f} years")
    print("rate percentiles 1,5,25,50,75,95,99:", np.percentile(points.rate, [1, 5, 25, 50, 75, 95, 99]).round(2))
    print("rate error median / 95 %:", points.rate_error.median().round(2), points.rate_error.quantile(0.95).round(2))
    gap = points.simple_rate - points.rate
    print("simple minus fitted: median", gap.median().round(2), "largest", gap.abs().max().round(1))
    stable = points[points.rate > -3]
    print("spread of the points above -3 mm/yr:", stable.rate.std().round(2), "median", stable.rate.median().round(2))
    for t in (-5, -10, -15, -20, -30, -50):
        print(f"rate < {t}: {(points.rate < t).sum() / 100:.1f} km2 (simple rate: {(points.simple_rate < t).sum() / 100:.1f})")

    # Zones: sinking points that touch, on the 100 m grid.
    col = ((points.easting - points.easting.min()) / CELL).round().astype(int)
    row = ((points.northing - points.northing.min()) / CELL).round().astype(int)
    assert not pd.DataFrame({"r": row, "c": col}).duplicated().any()
    points["zone"] = join(points.rate < SINKING, row, col)
    sizes = points[points.zone > 0].zone.value_counts()
    points["zone"] = points.zone.map({z: i for i, z in enumerate(sizes[sizes >= MIN_ZONE].index, 1)}).fillna(0).astype(int)
    rows = []
    for z, p in points[points.zone > 0].groupby("zone"):
        worst = p.loc[p.rate.idxmin()]
        rows.append({"zone": z, "km2": len(p) / 100, "median_rate": p.rate.median(), "worst_rate": worst.rate,
                     "median_total_mm": p.total_mm.median(), "worst_total_mm": p.total_mm.min(), "worst_lat": worst.lat, "worst_lon": worst.lon,
                     "height_m": p.height_ortho.median(), **{f"y{i}": p[f"year{i}"].median() for i in range(1, 6)}})
    zones = pd.DataFrame(rows).round(3)
    print(zones.round(2).to_string(index=False))

    # The main (largest) zone with other limits: the table of the report.
    limits = []
    for t in (-2, -5, -10, -15, -20):
        zone = pd.Series(join(points.rate < t, row, col))
        main_zone = zone == zone[zone > 0].value_counts().idxmax()
        limits.append({"limit": t, "main_zone_km2": main_zone.sum() / 100, "median_rate": points.rate[main_zone].median()})
    limits = pd.DataFrame(limits).round(2)
    print(limits.to_string(index=False))
    print("sinking points outside these zones:", ((points.rate < SINKING) & (points.zone == 0)).sum())
    print("yearly median, points above -3:", points.loc[points.rate > -3, [f"year{i}" for i in range(1, 6)]].median().round(2).tolist())
    points.round(4).to_csv(ROOT / "outputs" / "points.csv", index=False)
    zones.to_csv(ROOT / "outputs" / "zones.csv", index=False)
    limits.to_csv(ROOT / "outputs" / "limits.csv", index=False)


if __name__ == "__main__":
    main()
