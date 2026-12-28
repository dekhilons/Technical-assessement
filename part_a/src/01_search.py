"""Step 1: list every Sentinel-2 L2A image of the study area and period."""
import pandas as pd
from pystac_client import Client

from config import AOI, COLLECTION, OUTPUTS, PERIOD, STAC_URL, TILE


def main():
    search = Client.open(STAC_URL).search(
        collections=[COLLECTION], intersects=AOI, datetime=PERIOD,
        query={"s2:mgrs_tile": {"eq": TILE}},
    )
    rows = [{
        "date": item.datetime.date().isoformat(),
        "satellite": item.properties["platform"],
        # Cloud over the whole 110 km tile: a guide only, not the final filter.
        "tile_cloud_pct": round(item.properties["eo:cloud_cover"], 1),
        # Needed later: baselines >= 04.00 have a reflectance offset of -1000.
        "baseline": item.properties["s2:processing_baseline"],
        "nodata_pct": item.properties["s2:nodata_pixel_percentage"],
        "item_id": item.id,
    } for item in search.items()]
    scenes = pd.DataFrame(rows).sort_values(["date", "item_id"])

    repeated = scenes[scenes.duplicated("date", keep=False)]
    if not repeated.empty:
        raise SystemExit(f"More than one image on the same date:\n{repeated}")

    OUTPUTS.mkdir(exist_ok=True)
    scenes.to_csv(OUTPUTS / "scenes.csv", index=False)

    days = pd.to_datetime(scenes["date"])
    print(f"{len(scenes)} images, {scenes.date.min()} to {scenes.date.max()}")
    print(f"Longest gap between images: {days.diff().dt.days.max():.0f} days")
    print(scenes.groupby("satellite").size().to_string())
    print("Baselines:", scenes.baseline.unique(), "| max nodata %:", scenes.nodata_pct.max())
    print(scenes.groupby(scenes.date.str[:7]).tile_cloud_pct.agg(
        images="size", under_20=lambda c: (c < 20).sum(), median="median").to_string())


if __name__ == "__main__":
    main()
