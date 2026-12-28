
"""Method 4: WIW (Water In Wetlands), the main method.

Lefebvre et al. 2019 (doi 10.3390/rs11192210): a pixel is flooded, including under plants, if it is dark
in both NIR (B8A) and SWIR2 (B12). These are the published thresholds for Sentinel-2; nothing is tuned here.
"""
from water import read_reflectance, read_swir2

NIR_MAX, SWIR2_MAX = 0.1804, 0.1131


def water(date, scale=1.0):
    """`scale` moves both thresholds, to test how sensitive the result is (0.9 = 10 % lower)."""
    green, nir, swir1 = read_reflectance(date)
    return (nir <= NIR_MAX * scale) & (read_swir2(date) <= SWIR2_MAX * scale)
