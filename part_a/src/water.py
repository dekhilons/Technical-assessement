"""Shared by all methods: the dates to use, reading the bands, and the cloud."""
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import binary_dilation

from config import DATA, OUTPUTS
from grid import PIXEL

HA_PER_PIXEL = PIXEL**2 / 10_000
CLOUD_MARGIN = 3  # pixels, 60 m
PARTIAL = ["2025-04-22", "2025-05-15", "2025-09-12"]  # 10-30 % cloud: less certain, never the maximum or minimum


def accepted_dates():
    review = pd.read_csv(OUTPUTS / "date_review.csv")
    return review[review.decision == "accept"].reset_index(drop=True)


def all_dates():
    """The 44 accepted dates ("full") and the 3 with some cloud ("partial")."""
    first = accepted_dates()[["date", "cloud_mask"]].assign(level="full")
    second = pd.DataFrame({"date": PARTIAL, "cloud_mask": "use", "level": "partial"})
    return pd.concat([first, second]).sort_values("date").reset_index(drop=True)


def read_reflectance(date):
    """Green (B03), NIR (B8A) and SWIR1 (B11) reflectance."""
    with rasterio.open(DATA / "bands" / f"{date}.tif") as src:
        stored = src.read().astype("float32")
    # Correction can leave dark water at or below zero, which breaks the ratios.
    return ((stored - 1000) / 10000).clip(min=0.0001)


def read_swir2(date):
    """SWIR2 (B12) reflectance."""
    with rasterio.open(DATA / "b12" / f"{date}.tif") as src:
        return (src.read(1).astype("float32") - 1000) / 10000


def cloud_mask(date, setting):
    """True where the image cannot be used because of cloud."""
    with rasterio.open(DATA / "scl" / f"{date}.tif") as src:
        scl = src.read(1)
    if setting == "ignore":
        return np.zeros(scl.shape, bool)
    return binary_dilation(np.isin(scl, [8, 9, 10]), iterations=CLOUD_MARGIN)


def hidden_mask(date, setting, level):
    """Pixels left out: cloud, and on partial dates also the shadow SCL found."""
    hidden = cloud_mask(date, setting)
    if level == "partial":
        with rasterio.open(DATA / "scl" / f"{date}.tif") as src:
            hidden |= src.read(1) == 3
    return hidden
