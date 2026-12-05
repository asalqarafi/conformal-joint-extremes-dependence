#!/bin/bash
# Download the public NOAA GHCN-Daily records of two stations (New York Central Park, Boston Logan),
# keep the daily maximum temperature (TMAX, tenths of a degree C) for 1940-01-01..2025-12-31,
# and check the SHA-256 of the extracted files against the values used in the article.
# Source: NOAA NCEI, Global Historical Climatology Network - Daily (GHCN-Daily), public domain.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
URL=https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access
for ST in USW00094728 USW00014739; do
  curl -fsS -o data/${ST}_raw.csv "$URL/${ST}.csv"
  python3 - "$ST" <<'PY'
import csv, sys
st = sys.argv[1]
with open(f"data/{st}_raw.csv") as f, open(f"data/tmax_{st}.csv", "w") as g:
    g.write("date,tmax\n")
    for r in csv.DictReader(f):
        d = r["DATE"]
        if "1940-01-01" <= d <= "2025-12-31" and r["TMAX"].strip():
            g.write(f"{d},{int(r['TMAX'])}\n")
PY
  rm -f data/${ST}_raw.csv
done
sha256sum -c code/data.sha256
