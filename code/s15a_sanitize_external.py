"""s15a - Convert the downloaded open data to clean numeric CSV files (standard library only; run with `py -I`).

Inputs (downloaded, untrusted, kept in external_raw/):
  external_raw/metar/VTCC_2017_2024.csv  Iowa Environmental Mesonet ASOS/METAR archive, Chiang Mai airport (VTCC, WMO 48327), 2017-11 to 2024
  external_raw/power/<year>.csv          NASA POWER hourly point data (ALLSKY_SFC_SW_DWN, T2M, RH2M, WS10M), UTC, 2020-12 to 2024
Outputs: work/ext_metar.csv (t_utc, T_C, Td_C, RH), work/ext_power.csv (t_utc, GHI, T2M, RH2M, WS10M)
Only numeric fields are kept; any row that does not parse is dropped.
"""
import csv, os, sys, glob, math
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, "..", "external_raw"); W = os.path.join(HERE, "..", "work")
def num(s):
    try:
        v = float(s); return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None
n_in = n_out = 0
with open(os.path.join(RAW, "metar", "VTCC_2017_2024.csv"), newline="", encoding="utf-8", errors="replace") as f, \
     open(os.path.join(W, "ext_metar.csv"), "w", newline="") as g:
    r = csv.DictReader(f); w = csv.writer(g); w.writerow(["t_utc", "T_C", "Td_C", "RH"])
    for row in r:
        n_in += 1
        t = (row.get("valid") or "")[:16]
        if len(t) != 16 or t[4] != "-" or t[13] != ":": continue
        tf, df, rh = num(row.get("tmpf")), num(row.get("dwpf")), num(row.get("relh"))
        if tf is None or df is None or rh is None or not (0 < rh <= 100.5): continue
        w.writerow([t, round((tf - 32) / 1.8, 2), round((df - 32) / 1.8, 2), round(min(rh, 100.0), 2)]); n_out += 1
print("metar", n_in, n_out)
n_out = 0
with open(os.path.join(W, "ext_power.csv"), "w", newline="") as g:
    w = csv.writer(g); w.writerow(["t_utc", "GHI", "T2M", "RH2M", "WS10M"])
    for fn in sorted(glob.glob(os.path.join(RAW, "power", "*.csv"))):
        with open(fn, newline="", encoding="utf-8", errors="replace") as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) != 8 or not p[0].isdigit(): continue
                v = [num(x) for x in p]
                if any(x is None for x in v) or v[4] < -1: continue   # -999 = missing
                y, mo, d, hr = (int(x) for x in v[:4])
                w.writerow([f"{y:04d}-{mo:02d}-{d:02d} {hr:02d}:00", v[4], v[5], v[6], v[7]]); n_out += 1
print("power", n_out)
