"""The common 20 m pixel grid (UTM 29N) and the study area mask."""
import math

from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import transform_geom

from config import AOI

CRS = "EPSG:32629"
PIXEL = 20  # metres, so one pixel is 400 m2 = 0.04 ha

AOI_UTM = transform_geom("EPSG:4326", CRS, AOI)
_xs, _ys = zip(*AOI_UTM["coordinates"][0])
# Snap outwards to multiples of 20 m, which is how Sentinel-2 pixels are aligned.
LEFT, RIGHT = math.floor(min(_xs) / PIXEL) * PIXEL, math.ceil(max(_xs) / PIXEL) * PIXEL
# The study area's south corner reaches about 60 m past the tile edge. Stop at the edge:
# this drops 136 pixels (5.4 ha, 0.02 % of the area).
TILE_BOTTOM = 4090200
BOTTOM, TOP = max(TILE_BOTTOM, math.floor(min(_ys) / PIXEL) * PIXEL), math.ceil(max(_ys) / PIXEL) * PIXEL
WIDTH, HEIGHT = (RIGHT - LEFT) // PIXEL, (TOP - BOTTOM) // PIXEL
TRANSFORM = from_origin(LEFT, TOP, PIXEL, PIXEL)


def aoi_mask():
    """True for pixels whose centre is inside the study area."""
    return geometry_mask([AOI_UTM], (HEIGHT, WIDTH), TRANSFORM, invert=True)
