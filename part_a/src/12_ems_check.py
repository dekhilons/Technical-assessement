"""Step 12 (extra): test the method on a later flood mapped by Copernicus EMS.

EMS has no map of this area for October 2024 - September 2025. It does have one for a later
flood: activation EMSR861, area 14 (Sevilla), from the Sentinel-1 image of 9 February 2026.
The nearest clear Sentinel-2 image is 14 February 2026. Same rules, nothing tuned.

This tests the METHOD, not the 2024-2025 results. Limits:
- the images are 5 days apart;
- EMS maps from radar, which misses water under plants;
- EMS appears to leave out normal water (channels, lagoons), so water that only we find is
  not necessarily an error: read "found", not precision;
- the marsh was almost full, so a high "found" value is easier to reach.
"""
import importlib
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pystac_client import Client
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from scipy.ndimage import binary_dilation

from config import AOI, COLLECTION, DATA, OUTPUTS, STAC_URL, TILE
from grid import CRS, HEIGHT, TRANSFORM, WIDTH, aoi_mask
from method_4_wiw import NIR_MAX, SWIR2_MAX
from water import CLOUD_MARGIN, HA_PER_PIXEL

step2 = importlib.import_module("02_download")
EMS_NAME = "EMSR861_AOI14_DEL_MONIT02"
EMS_URL = f"https://rapidmapping.emergency.copernicus.eu/backend/EMSR861/AOI14/DEL_MONIT02/{EMS_NAME}_v1.zip"
S2_DATE = "2026-02-14"
BANDS = ["B03", "B8A", "B11", "B12", "SCL"]


def ems_flood():
    """The EMS 'Flooded area' polygons on our grid."""
    path = DATA / "ems" / f"{EMS_NAME}_v1.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(EMS_URL, headers={"User-Agent": "python-client"})
        with urllib.request.urlopen(request, timeout=90) as reply:
            path.write_bytes(reply.read())
    with zipfile.ZipFile(path) as files:
        shapes = json.load(files.open(f"{EMS_NAME}_observedEventA_v1.json"))["features"]
    shapes = [transform_geom("EPSG:4326", CRS, s["geometry"]) for s in shapes if s["geometry"]]
    return rasterize(shapes, (HEIGHT, WIDTH), transform=TRANSFORM, fill=0).astype(bool)


def sentinel2():
    path = DATA / "ems" / f"sentinel2_{S2_DATE}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        item = next(Client.open(STAC_URL).search(collections=[COLLECTION], intersects=AOI, datetime=S2_DATE,
                                                 query={"s2:mgrs_tile": {"eq": TILE}}).items())
        signed = step2.planetary_computer.sign(item)
        with ThreadPoolExecutor(5) as pool:
            np.save(path, np.stack(list(pool.map(lambda b: step2.read_band(signed, b).astype("float32"), BANDS))))
    *bands, scl = np.load(path)
    return [((b - 1000) / 10000).clip(min=0.0001) for b in bands] + [scl]


def main():
    ems = ems_flood()
    green, nir, swir1, swir2, scl = sentinel2()
    inside = aoi_mask()
    valid = inside & ~binary_dilation(np.isin(scl, [8, 9, 10]), iterations=CLOUD_MARGIN)
    methods = {"WIW": (nir <= NIR_MAX) & (swir2 <= SWIR2_MAX), "NDWI > 0": green > nir}
    rows = []
    for name, wet in methods.items():
        both = (valid & wet & ems).sum()
        rows.append({"method": name, "our_ha": (valid & wet).sum() * HA_PER_PIXEL, "ems_ha": (valid & ems).sum() * HA_PER_PIXEL,
                     "ems_flood_we_find_%": 100 * both / (valid & ems).sum(),
                     "our_water_in_ems_%": 100 * both / (valid & wet).sum(),
                     "area_we_call_flooded_%": 100 * (valid & wet).sum() / valid.sum()})
    table = pd.DataFrame(rows).round(1)
    table.to_csv(OUTPUTS / "ems_check.csv", index=False)
    print(table.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 7.8), layout="constrained")
    image = np.dstack([swir1 / 0.45, nir / 0.45, green / 0.25]).clip(0, 1)
    image[~inside] = 1
    axes[0].imshow(image)
    axes[0].set_title("Sentinel-2, 14 February 2026 (false colour)")
    wet = methods["WIW"]
    result = np.where(ems & wet, 1, np.where(wet, 2, np.where(ems, 3, 0))).astype(float)
    result[~valid] = 4
    result[~inside] = np.nan
    colours = ["#ece9e2", "#257de0", "#00b894", "#f47230", "#9a9a9a"]
    axes[1].imshow(result, cmap=ListedColormap(colours), vmin=-0.5, vmax=4.5, interpolation="nearest")
    axes[1].set_title("WIW (14 Feb) and EMS (radar, 9 Feb)")
    for ax in axes:
        ax.axis("off")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(colours, ["Dry in both", "Both flooded", "Only WIW", "Only EMS", "Cloud"])],
               loc="outside lower center", ncol=5)
    fig.savefig(OUTPUTS / "ems_check.png", dpi=90)


if __name__ == "__main__":
    main()
