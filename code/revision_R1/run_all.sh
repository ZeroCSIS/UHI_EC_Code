#!/bin/bash
# Runs steps s00 to s19 of the pipeline in order (about 40 minutes on 2 cores). Run from this folder: bash run_all.sh
# Optional first argument: name of the step to resume from, e.g.  bash run_all.sh s09_daily_cross_section
set -e
STEPS="s00_data s01_response_curves s02_daily_breakpoints s03_daily_three_regime s03b_marginal_shares s04_halfhourly_prep s05_halfhourly_heat_island
       s06_halfhourly_robustness s07_twoway_exceedance s08_hourly_replication s08b_station_panel s09_daily_cross_section s10_daily_cross_section_robustness
       s11_seasons s12_sign_change_temperature s13_seasons_robustness s15_pv_thermal_channel s16_feedback s17_weekly_cycle_placebo
       s18_figure_summary s19_figure_sign_reversal"
go=1; [ -n "$1" ] && go=0
for s in $STEPS; do
  [ "$s" = "$1" ] && go=1
  [ $go -eq 1 ] || continue
  echo "== $s"; python3 $s.py > ../logs_$s.txt 2>&1
done
echo ALL DONE
