"""s01b - Inverter clock audit and correction.

(1) Every logged day: power-weighted centroid of Pac minus the true solar noon (pvlib, 18.92N 98.93E,
    UTC+7) -> centroid offset. A healthy clock gives ~0 (+-15 min on cloudy days).
(2) 1-min LOG era (2024 files): the logger clock drifted. For each day we find the lag (1-min steps,
    +-7 h) that maximises the correlation between Pac and the on-site pyranometer G (RC logger, whose
    clock agrees with solar noon). Daily lags are smoothed with a centred 7-day running median and
    days with weak correlation take the smoothed value. Days without G use the centroid offset.
Outputs: work/inv5c.csv.gz, work/inv1c_2024.csv.gz (corrected local time), results/clock_audit.json,
         work/clock_daily.csv
"""
import os, json
import numpy as np, pandas as pd, pvlib

HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(HERE, "..", "work"); R = os.path.join(HERE, "..", "results")
LAT, LON = 18.92, 98.93

def solar_noon(days):
    loc = pvlib.location.Location(LAT, LON, tz="Etc/GMT-7")
    eot = pvlib.solarposition.equation_of_time_spencer71(days.dayofyear)
    return 12 + (105 - LON) * 4 / 60 - eot / 60  # hours local clock (UTC+7 meridian = 105E)

inv = pd.read_csv(os.path.join(W, "inv5.csv.gz"), parse_dates=["t"])
inv["day"] = inv.t.dt.normalize(); inv["h"] = inv.t.dt.hour + inv.t.dt.minute / 60
def centroid(g):
    p = g.Pac.clip(lower=0)
    return np.nan if p.sum() < 50 else float((p * g.h).sum() / p.sum())
cen = inv.groupby(["day", "src"]).apply(centroid, include_groups=False).rename("centroid").reset_index().dropna()
cen["noon"] = solar_noon(pd.DatetimeIndex(cen.day)).values
cen["cen_off_min"] = 60 * (cen.centroid - cen.noon)

# --- LOG era daily xcorr vs pyranometer
l1 = pd.read_csv(os.path.join(W, "inv1_2024.csv.gz"), parse_dates=["t"]).drop_duplicates("t").set_index("t").sort_index()
rc = pd.read_csv(os.path.join(W, "rc1.csv.gz"), parse_dates=["t"], index_col="t").G
rc = rc.where(rc > -20)
P = l1.Pac.resample("1min").mean()
lags = []
for day in sorted(P.index.normalize().unique()):
    p = P[day: day + pd.Timedelta("23h59min")].dropna()
    if p.clip(lower=0).sum() < 500: continue
    best = (np.nan, np.nan)
    g = rc[day - pd.Timedelta("8h"): day + pd.Timedelta("32h")]
    if g.notna().sum() > 600:
        pv = p.values; idx = p.index
        for lag in range(-420, 421, 1):
            gg = g.reindex(idx + pd.Timedelta(minutes=lag)).values
            m = ~np.isnan(gg)
            if m.sum() < 300: continue
            r = np.corrcoef(pv[m], gg[m])[0, 1]
            if np.isfinite(r) and (np.isnan(best[0]) or r > best[0]): best = (r, lag)
    lags.append((day, best[1], best[0]))
lg = pd.DataFrame(lags, columns=["day", "lag_min", "r"]).set_index("day")
lg["lag_used"] = lg.lag_min.where(lg.r > 0.9)
lg["lag_smooth"] = lg.lag_used.rolling("7D", center=True, min_periods=1).median()
lg["lag_final"] = lg.lag_used.fillna(lg.lag_smooth)
c1 = cen[cen.src == "log1"].set_index("day")
lg = lg.join(c1.cen_off_min, how="outer")
lg["lag_final"] = lg.lag_final.fillna(lg.lag_smooth.ffill().bfill())
lg["lag_final"] = lg.lag_final.fillna(-lg.cen_off_min).round()
lg.to_csv(os.path.join(W, "clock_daily.csv"))

# apply: true time = stamp + lag (lag = minutes such that G(t+lag) matches Pac(t))
def apply(df):
    d = df.copy(); d["day0"] = d.t.dt.normalize()
    d = d.merge(lg[["lag_final"]], left_on="day0", right_index=True, how="left")
    d["lag_final"] = d.lag_final.fillna(0)
    d["t"] = d.t + pd.to_timedelta(d.lag_final, unit="min")
    return d.drop(columns=["day0"])
l1c = apply(l1.reset_index())
l1c.to_csv(os.path.join(W, "inv1c_2024.csv.gz"), index=False)
csvpart = inv[inv.src == "csv5"].drop(columns=["day", "h"])
logpart = apply(inv[inv.src == "log1"].drop(columns=["day", "h"]))
logpart["t"] = logpart.t.dt.round("5min")
inv5c = pd.concat([csvpart, logpart.drop(columns=["lag_final"])]).drop_duplicates("t").sort_values("t")
inv5c.to_csv(os.path.join(W, "inv5c.csv.gz"), index=False)
cen["yr"] = cen.day.dt.year
aud = {"centroid_offset_min_median_by_year_src": {f"{k[0]}_{k[1]}": round(float(v), 1) for k, v in cen.groupby(["yr", "src"]).cen_off_min.median().items()},
       "log_era_days_xcorr": int(lg.lag_min.notna().sum()), "log_era_days_r_gt_0.9": int((lg.r > 0.9).sum()),
       "log_lag_min_quantiles": [float(q) for q in lg.lag_final.quantile([0, .1, .5, .9, 1])],
       "log_lag_monthly_median": {str(k.date()): float(v) for k, v in lg.lag_final.groupby(lg.index.to_period("M").to_timestamp()).median().items()}}
# post-correction check
x = inv5c[inv5c.src == "log1"].copy(); x["day"] = x.t.dt.normalize(); x["h"] = x.t.dt.hour + x.t.dt.minute / 60
cc = x.groupby("day").apply(centroid, include_groups=False).dropna()
aud["log_era_centroid_offset_after_min_median"] = round(float(60 * (cc - solar_noon(pd.DatetimeIndex(cc.index))).median()), 1)
json.dump(aud, open(os.path.join(R, "clock_audit.json"), "w"), indent=1)
print(json.dumps(aud, indent=1))
