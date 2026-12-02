# UHI_EC_Code

Code and result files for the article
"Temperature-driven sign reversal in rooftop photovoltaic–urban heat island interactions".

## Contents

| Path | Content |
|---|---|
| `code/preprocess.py` | Construction of UHI intensity and processing of the meteorological data |
| `code/revision_R1/` | Analysis and figure scripts of the revised manuscript: `s00`–`s27`, `si_halfhourly_tables.py`, and the helpers `fe.py`, `rest.py`, `est.py`, `rpaths.py` |
| `results/revision_R1/` | Result files from which the figures and supplementary tables of the revised manuscript are generated |
| `data/si_table_*.csv` | Descriptive tables of the summer panel prepared for the original submission |
| `code/analysis4_causal_uhi_power.py`, `code/figures/`, `results/temp_bins_cumulative_components_compare_full.csv`, `results/cleaning_log.txt`, `results/run_config.json` | Analysis script, figure scripts and results of the original submission, kept for the record; the revised manuscript does not use them |

## Data

The analysis uses smart-meter statistics of buildings with rooftop photovoltaics aggregated to 500-m grid cells, provided by the General Incorporated Association for Electricity Data Management under a research data-sharing agreement. Grid-level panels are not included in this repository. Access is subject to the provider's terms; requests should be addressed to the corresponding author. Meteorological observations are available from the Japan Meteorological Agency (AMeDAS).

The scripts expect the following panels in `data/` (paths are set in `rpaths.py`):

| File | Unit and period | Used for |
|---|---|---|
| `analysis_panel_summer_anonymized.parquet`, `revision_R1/cells.parquet` | cell × 30 min, 1 July–31 August 2024, 392 cells | summer analyses; source of the summer daily panels |
| `revision_R1/cell_day.parquet`, `cell_day_plus.parquet`, `cell_day_cross.parquet` | cell × day, summer, 16,194 complete cell-days in 266 cells | comparisons between days and between cells in summer |
| `revision_R1/cell_day_jan_sep.parquet` | cell × day, January–September 2024, 240 cells | sign-change and reversal temperatures |
| `revision_R1/cell_day_two_heats*.parquet` | cell × day with hourly profiles; July–August, June–September and May–September 2024 | Supplementary Note 5 |
| `revision_R1/station_hourly.parquet` | station × hour, summer | Supplementary Note 6 |

Variables: `D` total electricity use, `B` grid purchases, `S` PV self-consumption, `X` exports, `G = S + X` PV generation, `N = B − X` net grid load (kWh per cell and time step); `tmax`, `tmean` daily maximum and mean air temperature of the cell (°C); `uhi`, `uhi_mean` UHI intensity (°C); `mobility`, `mob` real-time population from mobile GPS; `contract_num`, `contract` number of contracts; `cap` PV capacity proxy of the cell; `sun` sunshine proxy; `precip`, `wind` precipitation and wind speed.

## Scripts

Requirements: Python 3 with numpy, pandas, pyarrow, scipy and matplotlib.

```
cd code/revision_R1
python3 s26_main_figures_v13.py
```

- The figure scripts `s18`, `s19`, `s22`, `s24`, `s26` and `s27` read the result files in `results/revision_R1/` only and run as they are.
- The estimation scripts read the panels listed above and write their result files to `results/revision_R1/`. `s00`, `s08b`, `s11` and `s21` build the panels from the provider's statistics and the station records.
