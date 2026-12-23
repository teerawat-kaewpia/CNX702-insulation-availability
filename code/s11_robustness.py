"""s11 - Robustness checks requested in review (statistics side).

(1) Nested temporal validation of the humidity-memory model: the memory time constant t_m is chosen
    inside each training fold (inner leave-one-year-out), with three specifications
    (hour only; + continuous time trend; + trend + weather controls) and two splits
    (leave-one-year-out and forward-chaining).
(2) Weather controls: dew-point depression, wind, cloud cover and solar radiation added to the memory model.
(3) ERA5 versus the on-site station (2025, the only overlap): bias and correlation of RH and air temperature.
(4) G0 sensitivity (0, 0.5, 1.0, 1.62 uS): dry and wet trends, memory model, wet-to-dry index (WDI).
(5) Array composition: humidity-conditioned trend as a continuous time trend with and without
    capacity-period fixed effects, excluding +-30 days around capacity changes, wet-dawn trend with
    period fixed effects, leave-one-capacity-period-out validation. Month-block bootstrap CIs.
(6) Missing data: coverage by year and month of year, next-day missingness after trip days.
(7) Diagnostic value of the 45 kOhm warning for next-morning trips.
(8) Empirical reconnection delay after insulation trips (1-min 2024 log).
Outputs: results/robustness.json
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, patsy
from common import *

rng = np.random.default_rng(1101)
mm = load_json("moisture_memory.json"); cond = load_json("conductance.json"); thr = load_json("thresholds.json")
G0 = cond["G0_uS"]
out = {}
def r2(y, p): y = np.asarray(y); p = np.asarray(p); return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

# ------------------------------------------------------------------ hourly data
h = pd.read_csv(os.path.join(W, "hourly_g.csv"), parse_dates=["t"], index_col="t")
e = load_era5(); rh = e.RH.clip(upper=100)
TAUS = [1, 3, 6, 12, 24, 48, 72, 168, 336, 720]
for tau in TAUS:
    h[f"RH_{tau}"] = rh.ewm(alpha=1 - np.exp(-1 / tau), adjust=False).mean().reindex(h.index)
h["tyr"] = (h.index - pd.Timestamp("2021-01-01")).days / 365.25
h["ssrd_k"] = h.ssrd / 1000
h = h.dropna(subset=["lg", "dpd", "ws10", "tcc", "ssrd_k"] + [f"RH_{t}" for t in TAUS])
h = h.sort_index()
h["period"] = (h.kWp_log != h.kWp_log.shift()).cumsum()
h["mkey"] = h.index.year * 12 + h.index.month
WX = " + dpd + ws10 + tcc + ssrd_k"
SPECS = {"hour": "", "hour+trend": " + tyr", "hour+trend+weather": " + tyr" + WX}

def fit_pred(form, tr, te):
    m = smf.ols(form, tr).fit(); return m.predict(te)

# (1) nested validation
years = sorted(h.yr.unique())
nested = {}
for sname, extra in SPECS.items():
    for split in ["loyo", "forward"]:
        res = []
        tests = years if split == "loyo" else years[1:]
        for y in tests:
            tr = h[h.yr != y] if split == "loyo" else h[h.yr < y]
            te = h[h.yr == y]
            # inner selection of t_m on training years only
            inner_years = sorted(tr.yr.unique())
            sc = {}
            for tau in TAUS:
                if len(inner_years) >= 2:
                    v = []
                    for y2 in inner_years:
                        a, b = tr[tr.yr != y2], tr[tr.yr == y2]
                        v.append(r2(b.lg, fit_pred(f"lg ~ RH_{tau} + C(hr){extra}", a, b)))
                    sc[tau] = np.mean(v)
                else:
                    # one training year: blocked CV by calendar quarter (contiguous 3-month blocks)
                    q = tr.index.quarter; v = []
                    for qq in sorted(np.unique(q)):
                        a, b = tr[q != qq], tr[q == qq]
                        if len(b) > 24 and len(a) > 24 and "tyr" not in extra:
                            v.append(r2(b.lg, fit_pred(f"lg ~ RH_{tau} + C(hr){extra}", a, b)))
                        elif len(b) > 24 and len(a) > 24:
                            v.append(r2(b.lg, fit_pred(f"lg ~ RH_{tau} + C(hr){extra.replace(' + tyr', '')}", a, b)))
                    sc[tau] = np.mean(v)
            tb = max(sc, key=sc.get)
            res.append(dict(test_year=int(y), t_m_chosen=int(tb), train_years=[int(v) for v in inner_years],
                            inner="leave-one-year-out" if len(inner_years) >= 2 else "blocked CV by calendar quarter (trend term dropped inside one year)",
                            r2=r2(te.lg, fit_pred(f"lg ~ RH_{tb} + C(hr){extra}", tr, te))))
        nested[f"{sname}|{split}"] = dict(folds=res, mean_r2=float(np.mean([r["r2"] for r in res])))
        print(sname, split, nested[f"{sname}|{split}"]["mean_r2"], [r["t_m_chosen"] for r in res])
out["nested_validation"] = nested

# (2) weather controls
ctl = smf.ols("lg ~ C(hr) + C(yr)" + WX, h).fit()
prof_ctl = []
for tau in TAUS:
    m = smf.ols(f"lg ~ RH_{tau} + C(hr) + C(yr)" + WX, h).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(h.index.normalize())[0]})
    prof_ctl.append(dict(t_m=tau, r2=float(m.rsquared), b=float(m.params[f"RH_{tau}"]), ci=[float(v) for v in m.conf_int().loc[f"RH_{tau}"]]))
pc = pd.DataFrame(prof_ctl); best_ctl = int(pc.loc[pc.r2.idxmax(), "t_m"])
out["weather_controls"] = dict(r2_controls_only=float(ctl.rsquared), profile=prof_ctl, best_t_m=best_ctl,
                               r2_best=float(pc.r2.max()), factor_per_10pct_at_best=float(np.exp(10 * pc.loc[pc.r2.idxmax(), "b"])))

# (3) ERA5 versus on-site station (2025)
st = pd.read_csv(os.path.join(W, "station1.csv.gz"), parse_dates=["t"], index_col="t")
sh = st[["RH", "Tair"]].resample("1h").mean().dropna()
j = sh.join(e[["RH", "t2m"]].rename(columns={"RH": "RH_era", "t2m": "T_era"}), how="inner").dropna()
s12 = sh.RH.ewm(alpha=1 - np.exp(-1 / 12), adjust=False).mean(); e12 = rh.ewm(alpha=1 - np.exp(-1 / 12), adjust=False).mean()
j["RH12_st"] = s12.reindex(j.index); j["RH12_era"] = e12.reindex(j.index)
uns = j[j.RH < 99]
out["era5_vs_station_2025"] = dict(
    n_hours=int(len(j)), period=[str(j.index.min()), str(j.index.max())],
    RH_bias_era_minus_station=float((j.RH_era - j.RH).mean()), RH_r=float(j.RH_era.corr(j.RH)),
    RH_rmse=float(np.sqrt(((j.RH_era - j.RH) ** 2).mean())),
    RH_bias_unsaturated=float((uns.RH_era - uns.RH).mean()), RH_r_unsaturated=float(uns.RH_era.corr(uns.RH)),
    RH12_r=float(j.RH12_era.corr(j.RH12_st)), RH12_bias=float((j.RH12_era - j.RH12_st).mean()),
    T_bias=float((j.T_era - j.Tair).mean()), T_r=float(j.T_era.corr(j.Tair)),
    share_station_RH_ge_99=float((j.RH >= 99).mean()), share_era_RH_ge_95=float((j.RH_era >= 95).mean()))

# (4) G0 sensitivity
dg = pd.read_csv(os.path.join(W, "daily_g.csv"), parse_dates=["day"], index_col="day")
def growth(s, col):
    return growth_boot(s, col)   # common.py: identical bootstrap to s06/s13
g0s = {}
for G0s in [0.0, 0.5, 1.0, G0]:
    d2 = dg.copy()
    for c in ["G_aft", "G_dawn"]:
        d2["g" + c[1:]] = ((d2[c] + G0 - G0s).clip(lower=0.01)) / d2.kWp
    wet = d2[d2.good & d2.moy.isin([7, 8, 9]) & (d2.yr >= 2020) & d2.g_dawn.notna()]
    dry = d2[d2.good & d2.moy.isin([1, 2, 3]) & (d2.yr >= 2020) & d2.g_aft.notna()]
    wdi = {}
    for y in range(2020, 2025):
        a = wet[wet.yr == y].g_dawn.median(); b = dry[dry.yr == y].g_aft.median()
        if np.isfinite(a) and np.isfinite(b): wdi[y] = float(np.log10(a / b))
    hh = h.copy(); hh["lg"] = np.log(((hh.Garr + G0 - G0s).clip(lower=0.01)) / hh.kWp_log)
    pr = {tau: smf.ols(f"lg ~ RH_{tau} + C(hr) + C(yr)", hh).fit().rsquared for tau in TAUS}
    bt = max(pr, key=pr.get)
    loyo = np.mean([r2(hh[hh.yr == y].lg, fit_pred(f"lg ~ RH_{bt} + C(hr)", hh[hh.yr != y], hh[hh.yr == y])) for y in years])
    g0s[f"{G0s:.2f}"] = dict(wet_dawn_trend=growth(wet, "g_dawn"), dry_aft_trend=growth(dry, "g_aft"), WDI_by_year=wdi,
                             best_t_m=int(bt), r2_best=float(pr[bt]), loyo_r2_best=float(loyo),
                             dry_aft_median_2024=float(dry[dry.yr == 2024].g_aft.median()), wet_dawn_median_2024=float(wet[wet.yr == 2024].g_dawn.median()))
    print("G0", G0s, g0s[f"{G0s:.2f}"]["wet_dawn_trend"]["pct_per_yr"], g0s[f"{G0s:.2f}"]["dry_aft_trend"]["pct_per_yr"], bt)
out["G0_sensitivity"] = g0s

# (5) array composition: humidity-conditioned continuous trend
tf, ts = int(mm["two_tau_best"]["tau_fast"]), int(mm["two_tau_best"]["tau_slow"])
for tau in {tf, ts}:
    if f"RH_{tau}" not in h:
        h[f"RH_{tau}"] = rh.ewm(alpha=1 - np.exp(-1 / tau), adjust=False).mean().reindex(h.index)
def trend_boot(df, form, nb=500):
    y, X = patsy.dmatrices(form, df, return_type="dataframe")
    beta = np.linalg.lstsq(X.values, y.values.ravel(), rcond=None)[0]; j = list(X.columns).index("tyr")
    keys = df.mkey.values; uk = np.unique(keys); idx = {k: np.where(keys == k)[0] for k in uk}; b = []
    for _ in range(nb):
        ii = np.concatenate([idx[k] for k in rng.choice(uk, len(uk))])
        try: b.append(np.linalg.lstsq(X.values[ii], y.values.ravel()[ii], rcond=None)[0][j])
        except Exception: pass
    return dict(pct_per_yr=float(100 * (np.exp(beta[j]) - 1)), ci=[float(100 * (np.exp(np.percentile(b, q)) - 1)) for q in (2.5, 97.5)],
                n_hours=int(len(df)), n_periods=int(df.period.nunique()))
base_form = f"lg ~ RH_{tf} + RH_{ts} + C(hr) + tyr"
chg = h.index[h.period != h.period.shift()][1:]
near = np.zeros(len(h), bool)
for c in chg: near |= (np.abs((h.index - c).days) <= 30)
comp = dict(
    main=trend_boot(h, base_form),
    period_FE=trend_boot(h, base_form + " + C(period)"),
    excl_30d_around_changes=trend_boot(h[~near], base_form),
    excl_30d_period_FE=trend_boot(h[~near], base_form + " + C(period)"),
    with_weather=trend_boot(h, base_form + WX))
# wet-dawn daily trend with capacity-period fixed effects (2020-2024)
dd = dg[dg.good & dg.moy.isin([7, 8, 9]) & (dg.yr >= 2020) & (dg.g_dawn > 0)].copy()
dd["period"] = (dd.kWp != dd.kWp.shift()).cumsum(); dd["tyr"] = (dd.index - pd.Timestamp("2020-01-01")).days / 365.25
dd["lg"] = np.log(dd.g_dawn); dd["mkey"] = dd.index.year * 12 + dd.index.month
comp["wet_dawn_period_FE"] = trend_boot(dd, "lg ~ tyr + C(period)")
comp["wet_dawn_no_FE"] = trend_boot(dd, "lg ~ tyr")
# leave-one-capacity-period-out (periods >= 30 days)
pl = h.groupby("period").apply(lambda s: s.index.normalize().nunique())
lp = []
for pid in pl[pl >= 30].index:
    tr, te = h[h.period != pid], h[h.period == pid]
    lp.append(dict(period=int(pid), kWp=float(te.kWp_log.iloc[0]), start=str(te.index.min().date()), days=int(pl[pid]),
                   r2=r2(te.lg, fit_pred(f"lg ~ RH_12 + C(hr) + tyr", tr, te))))
comp["leave_one_period_out"] = dict(folds=lp, median_r2=float(np.median([r["r2"] for r in lp])))
out["array_composition"] = comp
for k, v in comp.items():
    if "pct_per_yr" in v: print(k, round(v["pct_per_yr"], 1), [round(c, 1) for c in v["ci"]])

# (6) missing data
d = attach_capacity(load_inv5())
days = pd.Series(1, index=pd.DatetimeIndex(d.t.dt.normalize().unique())).sort_index()
span = pd.date_range("2017-11-01", "2024-12-31")
cov = pd.Series(span.isin(days.index), index=span)
dt_ = pd.read_csv(os.path.join(W, "day_table.csv"), parse_dates=["day"], index_col="day")
trip_days = dt_.index[dt_.trip_any.astype(bool)]
nxt = lambda idx: pd.Series([(i + pd.Timedelta(days=1)) in days.index for i in idx])
nontrip = dt_.index[~dt_.trip_any.astype(bool)]
wet_m = cov.index.month.isin([6, 7, 8, 9, 10, 11])
out["missing_data"] = dict(
    coverage_by_year={int(y): float(v) for y, v in cov.groupby(cov.index.year).mean().items()},
    coverage_by_moy={int(m): float(v) for m, v in cov[cov.index.year >= 2020].groupby(cov[cov.index.year >= 2020].index.month).mean().items()},
    coverage_wet_season_2020_24=float(cov[(cov.index.year >= 2020) & wet_m].mean()),
    coverage_dry_season_2020_24=float(cov[(cov.index.year >= 2020) & ~wet_m].mean()),
    next_day_logged_after_trip=float(nxt(trip_days).mean()), next_day_logged_after_nontrip=float(nxt(nontrip).mean()),
    n_trip_days=int(len(trip_days)), n_days_logged=int(cov.sum()), n_days_span=int(len(cov)))

# (7) warning (3601) as a predictor of next-morning trips
x = d[(d.t >= "2021-01-01")].copy(); x["day"] = x.t.dt.normalize(); x["h"] = x.t.dt.hour
eve = x[(x.h >= 19) & (x.h < 21)].groupby("day").ErrNo.apply(lambda s: bool((s == 3601).any()))
morn = x[(x.h >= 4) & (x.h < 11)].groupby("day").ErrNo.apply(lambda s: bool((s == 3501).any()))
pair = pd.DataFrame({"warn": eve.reindex(morn.index - pd.Timedelta(days=1)).values, "trip": morn.values}, index=morn.index).dropna()
pair = pair.astype(bool)
tp = int((pair.warn & pair.trip).sum()); fp = int((pair.warn & ~pair.trip).sum()); fn = int((~pair.warn & pair.trip).sum()); tn = int((~pair.warn & ~pair.trip).sum())
out["warning_as_predictor"] = dict(n=int(len(pair)), base_rate=float(pair.trip.mean()), recall=tp / max(tp + fn, 1),
                                   precision=tp / max(tp + fp, 1), false_alarm_rate=fp / max(fp + tn, 1),
                                   share_evenings_with_warning=float(pair.warn.mean()))

# (8) reconnection delay after trips (1-min 2024)
l1 = pd.read_csv(os.path.join(W, "inv1c_2024.csv.gz"), parse_dates=["t"]).drop_duplicates("t").sort_values("t").reset_index(drop=True)
l1 = l1[l1.t >= "2024-01-01"].reset_index(drop=True)
a = l1.ErrNo == 3501; ends = l1.index[(~a) & a.shift(1, fill_value=False)]
dl = []
for i in ends:
    t0 = l1.t[i]; s = l1[(l1.t >= t0) & (l1.t < t0.normalize() + pd.Timedelta(hours=20))]
    on = s[(s.Pac > 1)]
    if len(on): dl.append((on.t.iloc[0] - t0).total_seconds() / 60)
dl = np.array(dl)
out["reconnection_delay_min"] = dict(n=int(len(dl)), median=float(np.median(dl)), q25=float(np.percentile(dl, 25)), q75=float(np.percentile(dl, 75)),
                                    share_le_5min=float(np.mean(dl <= 5)))
save_json(out, "robustness.json")
import json; print(json.dumps({k: v for k, v in out.items() if k not in ("nested_validation", "weather_controls", "G0_sensitivity", "array_composition")}, indent=1))
