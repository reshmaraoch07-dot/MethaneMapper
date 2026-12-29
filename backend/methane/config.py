"""Shared settings: study region, grid, file locations."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW, SWATHS, GRIDS = DATA / "raw", DATA / "swaths", DATA / "grids"
MODELS = ROOT / "models"
DB_URL = f"sqlite:///{(DATA / 'methane.db').as_posix()}"

# Study region (India) and regular grid. 0.1 degree is roughly 11 km, a little
# coarser than a TROPOMI pixel (5.5 x 7 km), so most cells hold 1-3 soundings.
LAT_MIN, LAT_MAX = 8.0, 36.0
LON_MIN, LON_MAX = 68.0, 97.6
RES = 0.1
NY = round((LAT_MAX - LAT_MIN) / RES)
NX = round((LON_MAX - LON_MIN) / RES)
LATS = LAT_MIN + (np.arange(NY) + 0.5) * RES  # row 0 is the south edge
LONS = LON_MIN + (np.arange(NX) + 0.5) * RES

KM_PER_DEG = 111.2
CELL_KM = RES * KM_PER_DEG

# 1 ppb of extra CH4 in a dry column, in kg/m2, at 1000 hPa:
# 1e-9 * (M_CH4 / M_air) * p / g
KG_M2_PER_PPB = 1e-9 * (16.04 / 28.96) * 1.0e5 / 9.81

QA_MIN = 0.5  # ESA's recommended quality cut for methane
