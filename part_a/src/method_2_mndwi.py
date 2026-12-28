"""Method 2: MNDWI. The same idea as NDWI, with SWIR1 instead of NIR."""
from water import read_reflectance


def values(date):
    green, nir, swir1 = read_reflectance(date)
    return (green - swir1) / (green + swir1)


def water(date):
    return values(date) > 0
