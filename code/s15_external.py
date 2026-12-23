"""s15 - External checks with free open data (no open R_iso data exist; see Table S19).

(A) Independent humidity: METAR reports of Chiang Mai airport (VTCC, WMO 48327; Iowa Environmental Mesonet archive, ~17 km from the plant)
    against ERA5 over the whole insulation record (2017-2024).
(B) Moisture-memory model re-estimated with the independent METAR humidity instead of ERA5, on the same hours: leave-one-year-out R2
    profile over t_m, best t_m, strict 2024 holdout (trained on 2021-2023), two-time-constant model.
(C) Independent irradiance: NASA POWER hourly satellite-derived GHI against the plant pyranometer (time alignment by cross-correlation).
(D) External available-power baseline: the b2 rule driven by NASA POWER irradiance instead of the plant pyranometer; event-attributed loss
    on the same events, and accuracy in normal operation.
(E) Pyranometer gaps: with NASA POWER irradiance the event-attributed loss can be estimated for the records that lack on-site irradiance
    (step 4 of Table S12), so the loss is evaluated on the full 2,073 MWh of records with valid R_iso and logged capacity.
Inputs: work/ext_metar.csv, work/ext_power.csv (from s15a, open data), plant records. Output: results/external.json
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from common import *

EX = {}
# ------------------------------------------------------------------ (A) humidity
mt = pd.read_csv(os.path.join(W, "ext_metar.csv"), parse_dates=["t_utc"]).set_index("t_utc").sort_index()
mt.index = mt.index + pd.Timedelta(hours=7)                       # UTC -> local, as for ERA5 (s02)
mh = mt.RH.resample("1h").mean().interpolate(limit=3)
e = load_era5(); rh_e = e.RH.clip(upper=100)
j = pd.concat([rh_e.rename("era5"), mh.rename("metar")], axis=1).dropna()
j = j[(j.index >= "2017-11-01") & (j.index < "2025-01-01")]
tau12 = lambda s: s.ewm(alpha=1 - np.exp(-1 / 12), adjust=False).mean()
j12 = pd.concat([tau12(rh_e).rename("era5"), tau12(mh.dropna()).rename("metar")], axis=1).dropna().loc[j.index.min():j.index.max()]
EX["humidity"] = dict(n_hours=int(len(j)), period=[str(j.index.min()), str(j.index.max())], bias_era5_minus_metar=float((j.era5 - j.metar).mean()),
                      r=float(j.era5.corr(j.metar)), rmse=float(np.sqrt(((j.era5 - j.metar) ** 2).mean())), r_RH12=float(j12.era5.corr(j12.metar)),
                      share_metar_ge_95=float((j.metar >= 95).mean()), share_era5_ge_95=float((j.era5 >= 95).mean()),
                      metar_coverage_hours_share=float(mh.loc["2017-11-01":"2024-12-31"].notna().mean()))
print("A", EX["humidity"])

# ------------------------------------------------------------------ (B) memory model with independent humidity
h = pd.read_csv(os.path.join(W, "hourly_g.csv"), parse_dates=["t"], index_col="t")
h = h[(h.index.year >= 2021) & (h.index.year <= 2024)]
TAUS = [1, 3, 6, 12, 24, 48, 168]
def addrh(hh, src, lab):
    for t_ in TAUS + [720]:
        hh[f"{lab}_{t_}"] = src.ewm(alpha=1 - np.exp(-1 / t_), adjust=False).mean().reindex(hh.index)
    return hh
h = addrh(h, rh_e, "E"); h = addrh(h, mh.interpolate(limit=24), "M")
h = h.dropna(subset=["lg"] + [f"{s}_{t}" for s in "EM" for t in TAUS + [720]])
def r2(y, p): return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
mem = {}
for lab, name in [("E", "ERA5"), ("M", "METAR")]:
    prof = {}
    for t_ in TAUS:
        rr = [r2(h[h.yr == y].lg, smf.ols(f"lg ~ {lab}_{t_} + C(hr)", h[h.yr != y]).fit().predict(h[h.yr == y])) for y in sorted(h.yr.unique())]
        prof[t_] = float(np.mean(rr))
    bt = max(prof, key=prof.get)
    tr, te = h[h.yr <= 2023], h[h.yr == 2024]
    # strict holdout: t_m selected by leave-one-year-out inside the training years 2021-2023 only, then evaluated once on 2024
    prof_tr = {t_: float(np.mean([r2(tr[tr.yr == y].lg, smf.ols(f"lg ~ {lab}_{t_} + C(hr)", tr[tr.yr != y]).fit().predict(tr[tr.yr == y]))
                                  for y in sorted(tr.yr.unique())])) for t_ in TAUS}
    tsel = max(prof_tr, key=prof_tr.get)
    hold = {t_: r2(te.lg, smf.ols(f"lg ~ {lab}_{t_} + C(hr)", tr).fit().predict(te)) for t_ in TAUS}
    m2 = smf.ols(f"lg ~ {lab}_12 + {lab}_720 + C(hr) + C(yr)", h).fit()
    mem[name] = dict(spec="lg ~ RH_tm + C(hour)", loyo_r2_by_tm=prof, best_t_m=int(bt), loyo_r2_best=prof[bt], holdout2024_r2_by_tm=hold,
                     train_loyo_r2_by_tm=prof_tr, holdout2024_t_m_selected_on_training=int(tsel), holdout2024_r2_strict=float(hold[tsel]),
                     holdout2024_best_t_m_posthoc=int(max(hold, key=hold.get)), holdout2024_r2_posthoc_max=float(max(hold.values())),
                     two_tau_r2=float(m2.rsquared), b_fast=float(m2.params[f"{lab}_12"]), b_slow=float(m2.params[f"{lab}_720"]),
                     factor_per_10pct_RH12=float(np.exp(10 * smf.ols(f"lg ~ {lab}_12 + C(hr) + C(yr)", h).fit().params[f"{lab}_12"])))
EX["memory"] = dict(n_hours=int(len(h)), models=mem)
print("B", {k: (v["best_t_m"], round(v["loyo_r2_best"], 3), v["holdout2024_t_m_selected_on_training"], round(v["holdout2024_r2_strict"], 3)) for k, v in mem.items()})

# ------------------------------------------------------------------ (C) irradiance
pw = pd.read_csv(os.path.join(W, "ext_power.csv"), parse_dates=["t_utc"]).set_index("t_utc").sort_index()
G5 = load_G5()
best = None
for sh in [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]:
    s = pw.GHI.copy(); s.index = s.index + pd.Timedelta(hours=7 + sh)
    s5 = s.resample("5min").interpolate().reindex(G5.index)
    jj = pd.concat([G5, s5.rename("P")], axis=1).dropna(); jj = jj[(jj.G > 20) | (jj.P > 20)]
    r_ = float(jj.G.corr(jj.P))
    if best is None or r_ > best[1]: best = (sh, r_)
SH = best[0]
pg = pw.GHI.copy(); pg.index = pg.index + pd.Timedelta(hours=7 + SH)
P5 = pg.resample("5min").interpolate().clip(lower=0).rename("Iext")
jj = pd.concat([G5, P5], axis=1).dropna()
dd = jj.resample("1D").sum() * 5 / 60 / 1000; dd = dd[(dd.G > 0.5) & (dd.Iext > 0.5)]
hh_ = jj.resample("1h").mean(); hh_ = hh_[(hh_.G > 20) | (hh_.Iext > 20)]
EX["irradiance"] = dict(shift_h=SH, r_5min=best[1], r_hourly=float(hh_.G.corr(hh_.Iext)), r_daily=float(dd.G.corr(dd.Iext)),
                        ratio_daily_median_plane_over_ghi=float((dd.G / dd.Iext).median()), n_days=int(len(dd)),
                        nMBE_daily_pct=float(100 * (dd.Iext - dd.G).mean() / dd.G.mean()))
print("C", EX["irradiance"])

# ------------------------------------------------------------------ (D)/(E) external available-power baseline
from avail_core import x, R_GATE, MAIN, BASE, cls_trip, cls_gate
d0 = attach_capacity(load_inv5())
d0 = d0[(d0.t >= "2020-12-17") & d0.Riso.between(0.1, 1000) & (d0.kWp_log > 0)].copy().sort_values("t").reset_index(drop=True)
d0 = d0.merge(P5, left_on="t", right_index=True, how="left").merge(G5.rename("G"), left_on="t", right_index=True, how="left")
d0 = d0[d0.Iext.notna()].reset_index(drop=True)
d0["day"] = d0.t.dt.normalize(); d0["hh"] = d0.t.dt.hour + d0.t.dt.minute / 60; d0["yr"] = d0.t.dt.year
nrm = d0.ErrNo.isin([0, 3601]) & (d0.Pac > 1)
mid = d0[nrm & (d0.hh >= 10) & (d0.hh < 14) & (d0.Iext > 600)].copy(); mid["k"] = mid.Pac / (mid.Iext / 1000)
kd = mid.groupby("day").k.agg(lambda s: s.median() if len(s) >= 6 else np.nan)
ks = kd.reindex(pd.date_range(kd.index.min(), kd.index.max())).rolling(15, center=True, min_periods=3).median()
d0["P_ext"] = d0.day.map(kd).fillna(d0.day.map(ks)) * d0.Iext / 1000
d0 = d0[d0.P_ext.notna()].reset_index(drop=True)
first_on = d0[d0.Pac > 1].groupby("day").t.min(); mornmin = d0[(d0.hh >= 4) & (d0.hh < 10)].groupby("day").Riso.min()
pre = d0.t < d0.day.map(first_on).fillna(d0.day + pd.Timedelta(days=1))
trip = (d0.ErrNo == 3501) & (d0.Iext > 20)
gate = pre & (d0.day.map(mornmin) < 1.5 * R_GATE) & d0.ErrNo.isin([0, 3601]) & (d0.Iext > 20) & ~trip
sh_ = (d0.P_ext - d0.Pac).clip(lower=0) * 5 / 60
gap = d0.G.isna()
def lossrec(m):
    return dict(E_MWh=float(d0.Pac[m].sum() * 5 / 60 / 1000), trip_kWh=float(sh_[trip & m].sum()), gate_kWh=float(sh_[gate & m].sum()),
                loss_pct=float(100 * sh_[(trip | gate) & m].sum() / (d0.Pac[m].sum() * 5 / 60)), n_days=int(d0.day[m].nunique()))
nm = nrm & (d0.Iext > 50) & ~trip
err = (d0.P_ext - d0.Pac)[nm & ~gap]
# same records as the main analysis (on-site irradiance available) and b2 for comparison on identical steps
xm = x[["t", "P_" + MAIN, "Pac"]].merge(d0[["t", "P_ext"]], on="t", how="inner")
# like-for-like comparison on common timestamps: steps present in both the main data set (x) and the satellite-driven set (d0)
xc = x[["t", "Pac", "P_" + MAIN]].assign(ev_trip=cls_trip.values, ev_gate=cls_gate.values)
xc = xc.merge(d0[["t", "P_ext"]].assign(ext_trip=trip.values, ext_gate=gate.values), on="t", how="inner")
Ec = float(xc.Pac.sum() * 5 / 60)
def short(P, m): return float(((xc[P] - xc.Pac).clip(lower=0) * 5 / 60)[m].sum())
common = dict(n_records=int(len(xc)), n_days=int(xc.t.dt.normalize().nunique()), E_MWh=Ec / 1000,
              onsite_b2_onsite_events=dict(trip_kWh=short("P_" + MAIN, xc.ev_trip), gate_kWh=short("P_" + MAIN, xc.ev_gate)),
              satellite_onsite_events=dict(trip_kWh=short("P_ext", xc.ev_trip), gate_kWh=short("P_ext", xc.ev_gate)),
              satellite_satellite_events=dict(trip_kWh=short("P_ext", xc.ext_trip), gate_kWh=short("P_ext", xc.ext_gate)))
for k in ["onsite_b2_onsite_events", "satellite_onsite_events", "satellite_satellite_events"]:
    common[k]["loss_pct"] = 100 * (common[k]["trip_kWh"] + common[k]["gate_kWh"]) / Ec
common["main_data_set"] = dict(n_records=int(len(x)), n_days=int(x.day.nunique()), E_MWh=float(x.Pac.sum() * 5 / 60 / 1000))
print("common", common)
EX["available_power"] = dict(
    common_timestamps=common,
    method=dict(parameter="ALLSKY_SFC_SW_DWN (CERES SYN1deg all-sky surface shortwave downward irradiance, GHI), hourly, UTC",
                time_shift_h=SH, time_note="UTC + 7 h to local time; the additional shift maximises the 5-min correlation with the plant pyranometer "
                "(an hourly mean is centred half an hour after its time stamp)",
                interpolation="linear interpolation of the shifted hourly values to 5 min, negative values set to 0",
                scaling="P_ext = k_d * GHI/1000 with k_d the daily median of Pac/(GHI/1000) at 10-14 h, GHI > 600 W/m2, normal operation, >= 6 steps; "
                        "days without k_d use the 15-day running median; no transposition to the plane of array (tilt documented as 18 deg, azimuth not independently confirmed)"),
    main_records_external_baseline=lossrec(~gap), gap_records_external_baseline=lossrec(gap), all_records_external_baseline=lossrec(np.ones(len(d0), bool)),
    gap_by_year={int(y): lossrec(gap & (d0.yr == y)) for y in sorted(d0.yr[gap].unique())},
    accuracy_normal_with_onsite=dict(nRMSE_pct=float(100 * np.sqrt((err ** 2).mean()) / d0.Pac[nm & ~gap].mean()), MBE_pct=float(100 * err.mean() / d0.Pac[nm & ~gap].mean())),
    accuracy_normal_in_gaps=dict(nRMSE_pct=float(100 * np.sqrt(((d0.P_ext - d0.Pac)[nm & gap] ** 2).mean()) / d0.Pac[nm & gap].mean()),
                                 MBE_pct=float(100 * (d0.P_ext - d0.Pac)[nm & gap].mean() / d0.Pac[nm & gap].mean())),
    r_Pext_vs_b2_on_main_records=float(xm["P_" + MAIN].corr(xm.P_ext)), n_records=int(len(d0)), n_gap_records=int(gap.sum()))
print("D/E", {k: v for k, v in EX["available_power"].items() if k != "gap_by_year"})
# plant facts recoverable from the records (Section 2.1): AC power and DC operating voltage
inv = load_inv5(); on = inv[(inv.Pac > 0.5 * inv.Pac.quantile(0.999))]
EX["plant_facts"] = dict(first_record=str(inv.t.min()), Pac_max_kW=float(inv.Pac.max()), Pac_q999_kW=float(inv.Pac.quantile(0.999)),
                         Vpv_q05_q50_q95_at_high_power=[float(on.Vpv.quantile(q)) for q in (0.05, 0.5, 0.95)],
                         Vpv_max_recorded=float(inv.Vpv.quantile(0.9999)))
print("facts", EX["plant_facts"])
EX["sources"] = dict(metar="Iowa Environmental Mesonet ASOS/METAR archive, station VTCC (Chiang Mai International Airport), https://mesonet.agron.iastate.edu/request/download.phtml",
                     power="NASA POWER hourly API (ALLSKY_SFC_SW_DWN, T2M, RH2M, WS10M), https://power.larc.nasa.gov/, point 18.92N 98.93E")
save_json(EX, "external.json")
