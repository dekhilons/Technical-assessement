# Measuring floods and sinking ground from satellites

- **Part A, Doñana marshes:** how the flooded area changes from October 2024 to September 2025, using Sentinel-2 images.
- **Part B, Lorca (Murcia):** where the ground is sinking, how much and how fast, from December 2020 to November 2025, using EGMS radar data.

The methods, results and limits are explained in the two PDF reports.

## Content

| | Part A | Part B |
| --- | --- | --- |
| Report (PDF, 2 pages) | `part_a/report/report_part_a.pdf` | `part_b/report/report_part_b.pdf` |
| Notebook, step by step | `part_a/part_a_step_by_step.ipynb` | `part_b/part_b_showcase.ipynb` |
| Code | `part_a/src/` | `part_b/src/` |
| Results (tables and figures) | `part_a/outputs/` | `part_b/outputs/` |

## Setup

Python 3.12. From the repository root:

```
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Run

**Data**

- Part A: The images are downloaded automatically, without an account.
- Part B: put `lorca_egms_2020_2025.csv` (from `prueba_parteB_lorca.zip`) in `part_b/data/`.

**Notebooks.** Open them in VS Code (choose the `.venv` interpreter as kernel) or with `jupyter lab`. They run the scripts below if their results are missing.

**Scripts.** They can also be run one by one, in this order:

| Part A: `python part_a/src/...` | What it does |
| --- | --- |
| `01_search.py` | Lists the available images |
| `02_download.py` | Downloads the images and measures the cloud |
| `03_contact_sheet.py` | Makes pictures to check the dates |
| `07_landsat_test.py` | Comparison with Landsat |
| `08_flooded_area.py` | **Main step:** flooded hectares on each date with the four methods, cloud filling, and comparison with the Doñana Biological Station (EBD) figures |
| `09_rainfall.py` | Flooded area compared with rain and evaporation |
| `10_overlay.py` | Flooding drawn over the real images |
| `11_sentinel1.py` | Comparison with Sentinel-1 radar |
| `12_ems_check.py` | Extra check on a later flood (Copernicus EMS, February 2026) |
| `16_report_figures.py` | Figures of the report |

These Part A files are used by the scripts above and are not run directly:

| File | What it contains |
| --- | --- |
| `method_1_ndwi.py` | NDWI, the simple alternative |
| `method_2_mndwi.py` | MNDWI |
| `method_3_mndwi_otsu.py` | MNDWI with an automatic threshold (tested, not used for the results) |
| `method_4_wiw.py` | WIW, the main method |
| `water.py` | Valid dates, band reading and cloud mask |
| `config.py` | Settings: area, period, folders |
| `grid.py` | The common 20 m grid and the study area |

| Part B: `python part_b/src/...` | What it does |
| --- | --- |
| `01_velocity.py` | Sinking rate of each point, the sinking zones, and their area with other limits |
| `02_figures.py` | Map and movement over time |
| `03_background_map.py` | Sinking levels over a background map |
| `04_report_figures.py` | Figures of the report |
