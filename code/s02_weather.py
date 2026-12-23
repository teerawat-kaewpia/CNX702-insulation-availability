"""s02 - Site weather: ERA5 hourly (nearest cell to 18.92N 98.93E), on-site 1-min irradiance
logger (RC*.LOG, 2020-12..2024-12) and 1-min weather station (2024-08..2025-08, with RH/rain).
Outputs (local time, UTC+7):
  work/era5_site.csv      hourly t2m, d2m, ssrd, tcc, u10, v10, sp, stl1, RH
  work/rc1.csv.gz         1-min G (W/m2), T_a, T_b (two logger temperature channels, degC)
  work/station1.csv.gz    1-min G, wind, Tair, RH, rain
"""
import os, glob, re, io, sys
import numpy as np, pandas as pd, xarray as xr

LAT, LON = 18.92, 98.93
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "work")
from common import data_path
ERA = data_path("CNX702_ERA5")
ERA2 = os.environ.get("CNX702_ERA5_2") or ERA.replace("-1-001", "-1-002")   # second part of the ERA5 download, if split
ROOT = data_path("CNX702_RAW")
RC = os.path.join(ROOT, "702 kWp Solar Farm", "รังสีแสงอาทิตย์")
ST = data_path("CNX702_STATION")

def era5():
    series = {}
    for v in ["2t", "2d", "ssrd", "tcc", "10u", "10v", "sp", "stl1"]:
        files = sorted(set(glob.glob(os.path.join(ERA, v, "*.nc")) + glob.glob(os.path.join(ERA2, v, "*.nc"))),
                       key=os.path.basename)
        seen, parts = set(), []
        for f in files:
            if os.path.basename(f) in seen: continue
            seen.add(os.path.basename(f))
            with xr.open_dataset(f) as ds:
                latn = "latitude" if "latitude" in ds.coords else "lat"; lonn = "longitude" if "longitude" in ds.coords else "lon"
                tn = "valid_time" if "valid_time" in ds.coords else "time"
                var = [k for k in ds.data_vars if k not in ("number", "expver")][0]
                s = ds[var].sel({latn: LAT, lonn: LON}, method="nearest")
                if "expver" in s.dims: s = s.max("expver")
                if "number" in s.dims: s = s.isel(number=0)
                parts.append(pd.Series(s.values.ravel(), index=pd.to_datetime(s[tn].values)))
                if v == "2t" and len(parts) == 1:
                    print("ERA5 cell", float(s[latn]), float(s[lonn]))
        series[v] = pd.concat(parts).sort_index()
        series[v] = series[v][~series[v].index.duplicated()]
    e = pd.DataFrame(series)
    e.index = e.index + pd.Timedelta(hours=7)  # UTC -> local
    e["t2m"] = e.pop("2t") - 273.15; e["d2m"] = e.pop("2d") - 273.15; e["stl1"] = e["stl1"] - 273.15
    e["ssrd"] = e["ssrd"] / 3600.0  # J/m2 per hour -> W/m2 mean
    e["ws10"] = np.hypot(e.pop("10u"), e.pop("10v"))
    a, b = 17.625, 243.04
    e["RH"] = 100 * np.exp(a * e.d2m / (b + e.d2m)) / np.exp(a * e.t2m / (b + e.t2m))
    e.index.name = "t"
    e.to_csv(os.path.join(OUT, "era5_site.csv"))
    print("ERA5", e.index.min(), e.index.max(), len(e)); print(e.describe().round(2).T)

def rc_logs():
    rows = []
    for f in sorted(glob.glob(os.path.join(RC, "Irradiation 20*", "M*", "RC*.LOG"))):
        for line in open(f, "rb").read().decode("latin-1").splitlines():
            p = line.strip().split(",")
            if len(p) < 6 or not p[0].startswith("@"): continue
            try:
                t = pd.Timestamp("20" + p[1].replace("/", "-") + " " + p[2])
                rows.append((t, float(p[3]), float(p[4]), float(p[5])))
            except Exception:
                continue
    r = pd.DataFrame(rows, columns=["t", "G", "Ta_raw", "Tb_raw"]).drop_duplicates("t").sort_values("t")
    r = r.set_index("t").resample("1min").mean().dropna(how="all")
    r.to_csv(os.path.join(OUT, "rc1.csv.gz"))
    print("RC", r.index.min(), r.index.max(), len(r)); print(r.describe().round(1).T)

def station():
    import openpyxl
    rows = []
    for f in sorted(glob.glob(os.path.join(ST, "20*", "*.xlsx"))):
        b = os.path.basename(f).replace(",", " ").replace(".xlsx", "")
        try:
            day = pd.to_datetime(b, format="mixed", dayfirst=True)
        except Exception:
            print("date?", f); continue
        try:
            wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
        except Exception as ex:
            print("bad", f, ex); continue
        ws = wb["Data"] if "Data" in wb.sheetnames else wb[wb.sheetnames[0]]
        for i, r in enumerate(ws.iter_rows(values_only=True)):
            if i < 2 or r[0] is None or not hasattr(r[0], "hour"): continue
            vals = list(r[:14]) + [None] * max(0, 14 - len(r))
            rows.append((day + pd.Timedelta(hours=r[0].hour, minutes=r[0].minute), vals[3], vals[5], vals[6],
                         vals[9], vals[10], vals[11], vals[12], vals[13]))
        wb.close()
    s = pd.DataFrame(rows, columns=["t", "G", "Pout_kW", "Ppv", "ws", "wd", "Tair", "RH", "rain"])
    for c in s.columns[1:]: s[c] = pd.to_numeric(s[c], errors="coerce")
    s = s.drop_duplicates("t").sort_values("t").set_index("t")
    s.to_csv(os.path.join(OUT, "station1.csv.gz"))
    print("ST", s.index.min(), s.index.max(), len(s)); print(s.describe().round(2).T)

if __name__ == "__main__":
    which = sys.argv[1:] or ["era5", "rc", "station"]
    if "era5" in which: era5()
    if "rc" in which: rc_logs()
    if "station" in which: station()
