"""Method 3: MNDWI with an automatic threshold for each image (Otsu). Tested, not adopted.

Otsu always splits an image in two groups, so on dry dates it invents water. The threshold is
therefore also tried with limits of -0.15 to +0.25.
"""
import numpy as np

import method_2_mndwi

LIMITS = (-0.15, 0.25)


def otsu(values):
    """The threshold with the largest difference between the two groups."""
    counts, edges = np.histogram(values, 512, (-1, 1))
    n, total = counts.cumsum(), (counts * (edges[1:] + edges[:-1]) / 2).cumsum()
    ok = (n > 0) & (n < n[-1])
    low, high = n[ok], n[-1] - n[ok]
    return edges[1:][ok][(low * high * (total[ok] / low - (total[-1] - total[ok]) / high) ** 2).argmax()]


def water(date, use, limits=None):
    """`use`: the pixels from which the threshold is calculated (inside the area and without cloud)."""
    mndwi = method_2_mndwi.values(date)
    threshold = otsu(mndwi[use])
    if limits:
        threshold = np.clip(threshold, *limits)
    return mndwi > threshold
