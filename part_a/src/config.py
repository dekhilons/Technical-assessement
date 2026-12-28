"""Settings shared by all Part A scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
TILE = "29SQB"  # contains 99.98 % of the study area
PERIOD = "2024-10-01T00:00:00Z/2025-09-30T23:59:59Z"

# Study area from Table 2 of the brief (lon, lat, WGS84), closed ring.
AOI = {
    "type": "Polygon",
    "coordinates": [[[-6.45, 36.93], [-6.30, 36.93], [-6.30, 37.10],
                     [-6.45, 37.10], [-6.45, 36.93]]],
}
