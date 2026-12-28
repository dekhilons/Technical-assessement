"""Method 1: NDWI, the simple alternative.

Water reflects some green light and almost no near-infrared (NIR), so a pixel is water if green > NIR.
"""
from water import read_reflectance


def values(date):
    green, nir, swir1 = read_reflectance(date)
    return (green - nir) / (green + nir)


def water(date):
    return values(date) > 0
