"""Step 8: flooded hectares on every date, with the four methods.

Each method has its own file (method_1_ndwi.py ... method_4_wiw.py) and only says which pixels are water.
Clouds, filling and hectares are done here, in the same way for all of them, so that the comparison is fair.
Otsu is the exception: it was only tested, so its areas are before filling.
"""
import importlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import planetary_computer
from pystac_client import Client

import method_1_ndwi
import method_2_mndwi
import method_3_mndwi_otsu
import method_4_wiw
from config import COLLECTION, DATA, OUTPUTS, STAC_URL
from grid import aoi_mask
from water import HA_PER_PIXEL, all_dates, hidden_mask

MAX_GAP = 30  # days between the two clear dates used to fill a cloudy pixel
# Share of the marsh flooded, EBD-CSIC news of 3 July 2025, and our closest dates.
# https://www.ebd.csic.es/en/outreach/news/donana-enters-summer-exceptional-marshland-flooding
EBD_PEAK = 97.4  # 19 March 2025
EBD = [("November 2024", 15.0, ["2024-11-06", "2024-11-11"]), ("29 December 2024", 7.9, ["2024-12-31"]),
       ("30 January 2025", 67.8, ["2025-01-30"]), ("end of May 2025", 70.0, ["2025-05-25"]),
       ("29 June 2025", 47.0, ["2025-06-29"])]


def download_b12(dates):
    step2 = importlib.import_module("02_download")
    ids = pd.read_csv(OUTPUTS / "scenes.csv").set_index("date").item_id
    (DATA / "b12").mkdir(parents=True, exist_ok=True)
    todo = [d for d in dates if not (DATA / "b12" / f"{d}.tif").exists()]
    if todo:
        search = Client.open(STAC_URL).search(collections=[COLLECTION], ids=[ids[d] for d in todo])
        items = {i.id: i for i in search.items()}
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda d: step2.save(items[ids[d]], ["B12"], "uint16", DATA / "b12" / f"{d}.tif"), todo))


def fill_gaps(k, gaps, wet, hidden, day):
    """Flooded (1), dry (0) or unknown (-1) for the pixels `gaps` of date number k.

    Only the class is filled, never the reflectance, and only when the nearest clear dates
    before and after say the same and are at most MAX_GAP days apart.
    """
    def nearest(others):
        value, when = np.full(gaps.sum(), -1), np.zeros(gaps.sum())
        for j in others:
            new = (value < 0) & ~hidden[j][gaps]
            value[new], when[new] = wet[j][gaps][new], day[j]
        return value, when
    before, day_before = nearest(range(k - 1, -1, -1))
    after, day_after = nearest(range(k + 1, len(day)))
    agree = (before >= 0) & (before == after) & (day_after - day_before <= MAX_GAP)
    return np.where(agree, before, -1)


def test_filling(dates, wet, hidden, day):
    """Lay the large cloud shapes over pixels with a known answer, and fill them."""
    shapes = [h for h in hidden if h.sum() * HA_PER_PIXEL >= 1000]
    rows = []
    for k in range(1, len(day) - 1):
        right = wrong = unknown = 0
        for shape in shapes:
            gaps = shape & ~hidden[k]
            guess, truth = fill_gaps(k, gaps, wet, hidden, day), wet[k][gaps]
            right += ((guess >= 0) & (guess == truth)).sum()
            wrong += ((guess >= 0) & (guess != truth)).sum()
            unknown += (guess < 0).sum()
        rows.append({"date": dates.date[k], "right": right, "wrong": wrong, "unknown": unknown})
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUTS / "fill_test.csv", index=False)
    r, w, u = table[["right", "wrong", "unknown"]].sum()
    print(f"filling test: {100 * r / (r + w):.1f} % of filled pixels right, {100 * u / (r + w + u):.1f} % left unknown")


def main():
    dates, inside = all_dates(), aoi_mask()
    download_b12(dates.date)
    day = (pd.to_datetime(dates.date) - pd.Timestamp("2024-10-01")).dt.days.to_numpy()
    hidden = np.array([hidden_mask(r.date, r.cloud_mask, r.level)[inside] for r in dates.itertuples()])
    methods = {"wiw": method_4_wiw, "ndwi": method_1_ndwi, "mndwi": method_2_mndwi}
    wet = {name: np.array([method.water(d)[inside] for d in dates.date]) for name, method in methods.items()}
    ha = lambda mask: round(mask.sum() * HA_PER_PIXEL, 1)

    # *_ha: seen by the satellite. *_filled_ha: plus filled pixels. *_unknown_ha: still not known.
    rows = []
    for k, r in enumerate(dates.itertuples()):
        clear = ~hidden[k]
        row = {"date": r.date, "level": r.level, "hidden_ha": ha(hidden[k])}
        for name, maps in wet.items():
            guess = fill_gaps(k, hidden[k], maps, hidden, day)
            row |= {f"{name}_ha": ha(maps[k] & clear), f"{name}_filled_ha": round(ha(maps[k] & clear) + ha(guess == 1), 1),
                    f"{name}_unknown_ha": ha(guess < 0)}
        row |= {"wiw_thresholds_-10%_ha": ha(clear & method_4_wiw.water(r.date, 0.9)[inside]),
                "wiw_thresholds_+10%_ha": ha(clear & method_4_wiw.water(r.date, 1.1)[inside])}
        use = inside.copy()
        use[inside] = clear
        row |= {"otsu_ha": ha(method_3_mndwi_otsu.water(r.date, use) & use),
                "otsu_with_limits_ha": ha(method_3_mndwi_otsu.water(r.date, use, method_3_mndwi_otsu.LIMITS) & use)}
        rows.append(row)
    areas = pd.DataFrame(rows)
    areas.to_csv(OUTPUTS / "flooded_areas.csv", index=False)
    print(areas[areas.hidden_ha > 250][["date", "level", "hidden_ha", "wiw_ha", "wiw_filled_ha", "wiw_unknown_ha"]].to_string(index=False))
    test_filling(dates, wet["wiw"], hidden, day)

    # Compare with EBD as a share of each one's own maximum: the two areas are different.
    full = areas[areas.level == "full"].set_index("date")
    rows = []
    for name, percent, ours in EBD:
        row = {"EBD date": name, "our date": " and ".join(ours), "EBD": 100 * percent / EBD_PEAK}
        for label, col in (("WIW", "wiw_filled_ha"), ("MNDWI > 0", "mndwi_filled_ha"), ("NDWI > 0", "ndwi_filled_ha")):
            row[label] = 100 * full.loc[ours, col].mean() / full[col].max()
        rows.append(row)
    ebd = pd.DataFrame(rows).round(1)
    ebd.to_csv(OUTPUTS / "ebd_comparison.csv", index=False)
    print(ebd.to_string(index=False))
    print("mean difference from EBD (points):",
          {c: round(float((ebd[c] - ebd.EBD).abs().mean()), 1) for c in ("WIW", "MNDWI > 0", "NDWI > 0")})
    for c in ("wiw_filled_ha", "mndwi_filled_ha", "ndwi_filled_ha"):
        print(c, "maximum", full[c].max(), full[c].idxmax(), "| minimum", full[c].min(), full[c].idxmin())


if __name__ == "__main__":
    main()
