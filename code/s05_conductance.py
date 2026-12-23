"""s05 - Leakage-conductance physics of the plant.

G_leak = 1000/Riso [uS]; array conductance G_arr = G_leak - G0, G0 = 1/R_ceiling (inverter-internal
parallel path, the Riso ceiling). Specific conductance g = G_arr / P_DC [uS/kWp].

(A) Scaling test  G_arr = g * P_DC^beta:
    A1 panel regression of daily log G_arr (afternoon 14-17 h, operating & warm, and pre-dawn 00-04 h)
       on log P_DC with month-of-year and year fixed effects, months whose P99(Pac)/kWp is inconsistent
       with the operator log excluded; SEs clustered by calendar month;
    A2 natural experiment: every logged capacity step, 21 days before vs after, ratio of median G_arr
       compared with the capacity ratio.
(B) Moisture: hourly log g (2021-2024) vs ERA5 RH, dew-point depression, wind, cloud, hour-of-day and
    the on-site irradiance; nested models; partial effects. Station (2024-08..12, 1-min RH & rain) check.
(C) Ageing: yearly dry-season afternoon g and wet-season dawn g; log-linear growth rate with a
    day-block bootstrap.
Outputs: results/conductance.json, work/daily_g.csv, work/hourly_g.csv
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from common import *

rng = np.random.default_rng(7)
d = attach_capacity(load_inv5())
valid = d.Riso.between(0.1, 1000)
R_ceil = float(d.Riso[valid].quantile(0.995)); G0 = 1000.0 / R_ceil
d["Garr"] = (d.Gleak - G0).clip(lower=0.01)
d["day"] = d.t.dt.normalize(); d["h"] = d.t.dt.hour + d.t.dt.minute / 60
cap = load_capacity()
inv_m = d.groupby("month").Pac.quantile(0.99).rename("p99")
cap = cap.merge(inv_m, left_on="month", right_index=True, how="left")
cap["p99_per_kWp"] = cap.p99 / cap.kWp_log
good_months = set(cap[(cap.p99_per_kWp > 0.55) & (cap.p99_per_kWp < 0.90)].month)
good_months.discard(pd.Timestamp("2023-12-01")); good_months.discard(pd.Timestamp("2024-01-01"))

def win(lo, hi, extra=None):
    m = valid & (d.h >= lo) & (d.h < hi)
    if extra is not None: m &= extra
    return d[m].groupby("day").Garr.median()
daily = pd.DataFrame({"G_aft": win(14, 17, d.Pac > 5), "G_pre": win(0, 4), "G_eve": win(19, 23)})
daily["G_dawn"] = d[valid & (d.h >= 4) & (d.h < 10)].groupby("day").Garr.max()
daily["kWp"] = d.groupby("day").kWp_log.first()
daily["month"] = daily.index.to_period("M").to_timestamp(); daily["moy"] = daily.index.month; daily["yr"] = daily.index.year
daily["good"] = daily.month.isin(good_months) & (daily.kWp > 0)
for c in ["G_aft", "G_pre", "G_eve", "G_dawn"]:
    daily["g" + c[1:]] = daily[c] / daily.kWp
daily.index.name = "day"; daily.to_csv(os.path.join(W, "daily_g.csv"))
out = dict(R_ceiling_kohm=R_ceil, G0_uS=G0, n_days=int(len(daily)), n_good_days=int(daily.good.sum()),
           capacity_levels_kWp=sorted(map(float, daily[daily.good].kWp.dropna().unique())))

# (A1) panel
A1 = {}
for col in ["G_aft", "G_pre"]:
    s = daily[daily.good & daily[col].notna() & (daily[col] > 0)].copy()
    s["lg"] = np.log(s[col]); s["lp"] = np.log(s.kWp); s["cl"] = s.month.astype(str)
    for name, f in [("moyFE_yrFE", "lg ~ lp + C(moy) + C(yr)"), ("moyFE", "lg ~ lp + C(moy)")]:
        m = smf.ols(f, s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.cl)[0]})
        A1[f"{col}_{name}"] = dict(beta=float(m.params["lp"]), ci=[float(v) for v in m.conf_int().loc["lp"]], n=int(m.nobs),
                                  n_clusters=int(s.cl.nunique()), r2=float(m.rsquared))
    # dry-season only (Dec-Mar): moisture effect minimal
    s2 = s[s.moy.isin([12, 1, 2, 3])]
    m = smf.ols("lg ~ lp + C(moy) + C(yr)", s2).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s2.cl)[0]})
    A1[f"{col}_dry_moyFE_yrFE"] = dict(beta=float(m.params["lp"]), ci=[float(v) for v in m.conf_int().loc["lp"]], n=int(m.nobs))
out["A1_panel"] = A1
# G0 sensitivity on the main spec
sens = {}
for fac in [0.0, 2.0]:
    Ga = (d.Gleak - fac * G0).clip(lower=0.01)
    m_ = valid & (d.h >= 14) & (d.h < 17) & (d.Pac > 5)
    ga = Ga[m_].groupby(d.day[m_]).median().rename("ga")
    s = daily.join(ga)[lambda x: x.good & x.ga.notna()].copy()
    s["lg"] = np.log(s.ga); s["lp"] = np.log(s.kWp)
    m = smf.ols("lg ~ lp + C(moy) + C(yr)", s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.month.astype(str))[0]})
    sens[f"G0x{fac:g}"] = dict(beta=float(m.params["lp"]), ci=[float(v) for v in m.conf_int().loc["lp"]])
out["A1_G0_sensitivity"] = sens

# (A2) natural experiment around logged capacity steps
cm = cap.dropna(subset=["kWp_log"]).sort_values("month")
steps = []
for i in range(1, len(cm)):
    a, b = cm.iloc[i - 1], cm.iloc[i]
    if a.kWp_log > 0 and b.kWp_log > 0 and a.kWp_log != b.kWp_log and (b.month - a.month).days < 40:
        t0 = b.month
        if t0 == pd.Timestamp("2023-12-01"): continue
        for col in ["G_aft", "G_pre"]:
            bef = daily.loc[t0 - pd.Timedelta("21D"): t0 - pd.Timedelta("1D"), col].dropna()
            aft = daily.loc[t0: t0 + pd.Timedelta("20D"), col].dropna()
            if len(bef) >= 5 and len(aft) >= 5:
                steps.append(dict(month=str(t0.date()), col=col, kWp_before=a.kWp_log, kWp_after=b.kWp_log,
                                  cap_ratio=b.kWp_log / a.kWp_log, G_ratio=float(aft.median() / bef.median()),
                                  n_b=len(bef), n_a=len(aft)))
# add the data-identified Jan-2024 reconnection (1 -> ~7 arrays on 2024-01-24)
for col in ["G_aft", "G_pre"]:
    t0 = pd.Timestamp("2024-01-24")
    bef = daily.loc[t0 - pd.Timedelta("21D"): t0 - pd.Timedelta("1D"), col].dropna(); aft = daily.loc[t0: t0 + pd.Timedelta("20D"), col].dropna()
    if len(bef) >= 5 and len(aft) >= 5:
        steps.append(dict(month="2024-01-24", col=col, kWp_before=78.0, kWp_after=570.0, cap_ratio=570 / 78,
                          G_ratio=float(aft.median() / bef.median()), n_b=len(bef), n_a=len(aft)))
st = pd.DataFrame(steps); out["A2_steps"] = st.to_dict("records")
if len(st):
    for col in ["G_aft", "G_pre"]:
        s = st[st.col == col]
        if len(s) >= 3:
            b = np.polyfit(np.log(s.cap_ratio), np.log(s.G_ratio), 1)
            bt = []
            for _ in range(2000):
                ii = rng.integers(0, len(s), len(s)); xx = np.log(s.cap_ratio.values[ii]); yy = np.log(s.G_ratio.values[ii])
                if np.ptp(xx) > 0: bt.append(np.sum(xx * yy) / np.sum(xx * xx))
            out[f"A2_{col}_slope_through_origin"] = dict(beta=float(np.sum(np.log(s.cap_ratio) * np.log(s.G_ratio)) / np.sum(np.log(s.cap_ratio) ** 2)),
                                                         ci=[float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))], n_steps=len(s),
                                                         sign_agreement=float((np.sign(np.log(s.cap_ratio)) == np.sign(np.log(s.G_ratio))).mean()))

# (B) moisture, hourly 2021-2024
e = load_era5(); G5 = load_G5()
h = d[valid & (d.kWp_log > 0)].set_index("t")[["Garr", "kWp_log", "Pac"]].join(G5).resample("1h").mean()
h = h.join(e[["t2m", "d2m", "RH", "ws10", "tcc", "ssrd"]], how="inner").dropna(subset=["Garr", "kWp_log", "RH"])
h["g"] = h.Garr / h.kWp_log; h["lg"] = np.log(h.g); h["hr"] = h.index.hour; h["moy"] = h.index.month; h["yr"] = h.index.year
h["dpd"] = h.t2m - h.d2m; h["Gpoa"] = h.G.fillna(0) / 1000
h["RH_lag3"] = h.RH.rolling(3, min_periods=1).mean(); h["RH_24"] = h.RH.rolling(24, min_periods=12).mean()
h["RH_168"] = h.RH.rolling(168, min_periods=72).mean()
h = h.dropna(subset=["RH_168"])
h.index.name = "t"; h.to_csv(os.path.join(W, "hourly_g.csv"))
B = {}
forms = {"M0_moyFE_yrFE": "lg ~ C(moy) + C(yr)",
         "M1_+RH": "lg ~ RH + C(moy) + C(yr)",
         "M2_+RH_hr_G": "lg ~ RH + Gpoa + C(hr) + C(moy) + C(yr)",
         "M3_+memory": "lg ~ RH + RH_24 + RH_168 + Gpoa + C(hr) + C(moy) + C(yr)",
         "M4_weather_only": "lg ~ RH + RH_24 + RH_168 + dpd + ws10 + tcc + Gpoa + C(hr) + C(yr)"}
day_cl = pd.factorize(h.index.normalize())[0]
for k, f in forms.items():
    m = smf.ols(f, h).fit(cov_type="cluster", cov_kwds={"groups": day_cl})
    r = dict(r2=float(m.rsquared), n=int(m.nobs))
    for p in ["RH", "RH_24", "RH_168", "Gpoa", "dpd", "ws10", "tcc"]:
        if p in m.params: r[p] = [float(m.params[p]), *map(float, m.conf_int().loc[p])]
    B[k] = r
# leave-one-year-out skill of M4 (weather-only, no seasonal FE): R2 out of sample
oos = []
for y in sorted(h.yr.unique()):
    tr, te = h[h.yr != y], h[h.yr == y]
    m = smf.ols("lg ~ RH + RH_24 + RH_168 + dpd + ws10 + tcc + Gpoa + C(hr)", tr).fit()
    pr = m.predict(te); oos.append(dict(year=int(y), r2=float(1 - np.sum((te.lg - pr) ** 2) / np.sum((te.lg - te.lg.mean()) ** 2)), n=len(te)))
B["M4_noyr_leave_one_year_out"] = oos
# diurnal and RH-binned medians for figures
B["diurnal_median_g_by_season"] = {s: h[h.moy.isin(ms)].groupby("hr").g.median().round(4).to_dict()
                                   for s, ms in {"dry_DJFM": [12, 1, 2, 3], "hot_AM": [4, 5], "wet_JJAS": [6, 7, 8, 9], "post_ON": [10, 11]}.items()}
rb = pd.cut(h.RH_168, [0, 60, 65, 70, 75, 80, 85, 90, 101])
B["g_by_RH168_bin"] = h.groupby(rb, observed=True).g.agg(["median", "size"]).reset_index().astype({"RH_168": str}).to_dict("records")
out["B_moisture"] = B
# on-site station meteorology starts 2025-01 (after the inverter record) and its RH saturates at 99.9 %,
# so it is not used; ERA5 is the only humidity source.
# (C) ageing
C = {}
for col, months, lab in [("g_aft", [1, 2, 3], "dry_JFM_afternoon"), ("g_pre", [1, 2, 3], "dry_JFM_predawn"),
                         ("g_dawn", [7, 8, 9], "wet_JAS_dawn_max"), ("g_aft", [7, 8, 9], "wet_JAS_afternoon")]:
    s = daily[daily.good & daily.moy.isin(months) & daily[col].notna() & (daily[col] > 0)]
    yrmed = s.groupby("yr")[col].median()
    x = s.yr.values.astype(float); y = np.log(s[col].values)
    slope = np.polyfit(x, y, 1)[0]
    # block bootstrap by calendar month
    blocks = s.groupby("month").indices; keys = list(blocks)
    bt = []
    for _ in range(1000):
        ii = np.concatenate([blocks[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
        if np.ptp(x[ii]) > 0: bt.append(np.polyfit(x[ii], y[ii], 1)[0])
    C[lab] = dict(median_by_year={int(k): float(v) for k, v in yrmed.items()},
                  growth_pct_per_yr=float(100 * (np.exp(slope) - 1)),
                  ci=[float(100 * (np.exp(np.percentile(bt, 2.5)) - 1)), float(100 * (np.exp(np.percentile(bt, 97.5)) - 1))],
                  n_days=int(len(s)), years=sorted(map(int, s.yr.unique())))
out["C_ageing"] = C
save_json(out, "conductance.json")
import json; print(json.dumps(out, indent=1, default=str)[:9000])
