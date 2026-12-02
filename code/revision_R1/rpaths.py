"""Paths for the scripts of the revised analysis.
Layout assumed (ROOT = repository root): code/revision_R1/<this file>, data/, results/revision_R1/.
Set the environment variable UHI_ROOT to use another root."""
from pathlib import Path
import os
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("UHI_ROOT", HERE.parents[1]))
PANEL = ROOT / "data/analysis_panel_summer_anonymized.parquet"          # de-identified summer half-hourly panel
ARCH = ROOT / "data/revision_R1"
CACHE = Path(os.environ.get("UHI_CACHE", ROOT / "data/revision_R1")); CACHE.mkdir(parents=True, exist_ok=True)
OUT = Path(os.environ.get("UHI_OUT", ROOT / "results/revision_R1")); OUT.mkdir(parents=True, exist_ok=True)
FIG = Path(os.environ.get("UHI_FIG", ROOT / "figures/revision_R1")); FIG.mkdir(parents=True, exist_ok=True)
# Inputs that cannot be redistributed (README, "Reproducing the results"); only the scripts listed there read them.
RESTRICTED = Path(os.environ.get("UHI_RESTRICTED", ROOT / "restricted_inputs"))
WINTER = RESTRICTED / "analysis_panel_winter_anonymized.parquet"
WEATHER = RESTRICTED / "tidy_weather.parquet"
STATION_KEY = RESTRICTED / "station_id_key.csv"
GRID_KEY = RESTRICTED / "grid_id_key.csv"
LANDUSE = RESTRICTED / "si_landuse_station1km_by_station.csv"
MESH_SUMMARY = RESTRICTED / "appendix_map_mesh_summary_summer.csv"
MONTHLY = RESTRICTED / "monthly_panels"
