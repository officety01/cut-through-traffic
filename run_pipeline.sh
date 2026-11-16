#!/usr/bin/env bash
# Rebuild all data from scratch (~10 min). Downloads OSM, LODES and FDOT data.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw
for f in od/fl_od_main_JT00_2023.csv.gz fl_xwalk.csv.gz; do
  [ -f "data/raw/$(basename $f)" ] || curl -sSf -o "data/raw/$(basename $f)" "https://lehd.ces.census.gov/data/lodes/LODES8/fl/$f"
done
cd pipeline
for s in 01_network 02_demand 03_counts 04_assign 05_model; do echo "== $s"; python "$s.py"; done
