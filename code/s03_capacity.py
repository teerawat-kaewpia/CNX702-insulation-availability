"""s03 - Connected DC capacity history.
(a) operator log 'Operate 702 kW .docx' (monthly kWh and connected kWp, 9 arrays x 78 kWp);
(b) independent data check: daily irradiance-normalised peak power k_d = P95(Pac / (G/1000)) over
    10:00-14:00 with G > 600 W/m2 (2021-2024, on-site pyranometer), compared with the logged kWp.
Outputs: work/capacity_monthly.csv, results/capacity_check.json
"""
import os, glob, json, re
import numpy as np, pandas as pd, docx

HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(HERE, "..", "work"); R = os.path.join(HERE, "..", "results")
from common import data_path
ROOT = data_path("CNX702_RAW")
doc = docx.Document(glob.glob(os.path.join(ROOT, "702 kWp Solar Farm", "Operate*.docx"))[0])
rows = []
for r in doc.tables[0].rows[1:]:
    c = [x.text.strip() for x in r.cells]
    try:
        m = pd.to_datetime(c[0].strip(), format="%B %Y")
    except Exception:
        continue
    kwh = float(c[1].replace(",", "")) if c[1] else np.nan
    kwp = float(c[2]) if c[2] else np.nan
    note = " ".join(x for x in c[3:] if x)
    rows.append((m, kwh, kwp, note))
cap = pd.DataFrame(rows, columns=["month", "kWh_log", "kWp_log", "note"])
cap["n_arrays"] = cap.kWp_log / 78.0

inv = pd.read_csv(os.path.join(W, "inv5c.csv.gz"), parse_dates=["t"], usecols=["t", "Pac", "E-Total"])
inv["month"] = inv.t.dt.to_period("M").dt.to_timestamp()
etot = inv.groupby("month")["E-Total"].agg(lambda x: x.max() - x.min()).rename("kWh_counter")
days = inv.groupby("month").t.agg(lambda x: x.dt.normalize().nunique()).rename("days_logged")
cap = cap.merge(etot, on="month", how="left").merge(days, on="month", how="left")

rc = pd.read_csv(os.path.join(W, "rc1.csv.gz"), parse_dates=["t"], index_col="t")
G5 = rc.G.resample("5min", label="right", closed="right").mean()
x = inv.set_index("t").join(G5.rename("G"), how="inner")
x = x[(x.index.hour >= 10) & (x.index.hour < 14) & (x.G > 600) & (x.Pac > 1)]
x["k"] = x.Pac / (x.G / 1000)
kd = x.groupby(x.index.normalize()).k.agg(lambda s: s.quantile(0.95) if len(s) >= 6 else np.nan).dropna()
kd.index.name = "date"; kd.to_csv(os.path.join(W, "k_daily.csv"))
km = kd.groupby(kd.index.to_period("M").to_timestamp()).median().rename("k_month")
cap = cap.merge(km, left_on="month", right_index=True, how="left")
cap["k_per_kWp"] = cap.k_month / cap.kWp_log
cap.to_csv(os.path.join(W, "capacity_monthly.csv"), index=False)
ok = cap.dropna(subset=["k_month", "kWp_log"]); ok = ok[ok.kWp_log > 0]
slope, icpt = np.polyfit(ok.kWp_log, ok.k_month, 1)
r = np.corrcoef(ok.kWp_log, ok.k_month)[0, 1]
bal = cap.dropna(subset=["kWh_counter", "kWh_log"]); bal = bal[bal.kWh_log > 0]
out = dict(n_months_check=int(len(ok)), slope_kW_per_kWp=round(slope, 3), intercept_kW=round(icpt, 1), r=round(r, 3),
           k_per_kWp_median=round(float(ok.k_per_kWp.median()), 3), k_per_kWp_iqr=[round(float(q), 3) for q in ok.k_per_kWp.quantile([.25, .75])],
           log_vs_counter_kWh_median_abs_pct=round(float((100 * (bal.kWh_counter - bal.kWh_log).abs() / bal.kWh_log).median()), 2),
           mean_connected_kWp_2017_2024=round(float(cap[(cap.month >= "2017-11-01") & (cap.month <= "2024-11-01")].kWp_log.mean()), 1),
           months_full_702=int((cap.kWp_log == 702).sum()))
json.dump(out, open(os.path.join(R, "capacity_check.json"), "w"), indent=1)
print(cap.to_string()); print(out)
