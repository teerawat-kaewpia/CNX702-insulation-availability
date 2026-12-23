"""s20 - Analyses for the fifteenth internal review (existing data only; no new measurements).

(A) Energy-weighted leakage exceedance curve. With the array conductance per kWp g(t) = G_arr(t) / P_obs(t), G_arr = max(G_leak - G0, 0), and the available power
    per connected kWp p(t) = P_avail(t) / P_obs(t) (b2 baseline), the static (no hysteresis, no restart delay, no daily reset) energy share of a monitored block with tolerance tau_b is
        L0(tau_b) = sum_t p(t) 1[g(t) > tau_b] / sum_t p(t).
    Curves by year and by season (wet: May-Oct, dry: Nov-Apr), calendar-month block-bootstrap bands (2,000 resamples), the tolerances at which
    L0 reaches 1 % and 0.1 %, the steepest log-log slope, a forward check (tolerance for L0 = 1 % estimated on earlier years, energy share in
    the next year) and a comparison with the dynamic switching simulator (continuous monitor with hysteresis, and the start-up test).
(C) Humidity memory as a direct model comparison on identical test hours: M0 hour + season (two annual harmonics) + weather (t2m, wind, cloud, solar; no humidity),
    M1 = M0 + current RH, M2 = M1 + memory RH_tm, M3 = M2 + wetting/drying asymmetry (positive part of RH - RH_tm). t_m is selected inside the
    training years only. Tests: forward 2024 holdout (trained 2021-2023) and leave-one-year-out out-of-fold predictions; paired weekly-block
    bootstrap of the differences in MAE, RMSE and R2. ERA5 (main) and METAR (independent humidity). Wetting versus drying at similar current RH.
(E) Artificial event masking of the available-power counterfactual: every observed trip or dew-gated window (clock times) is masked on matched
    normal days (same year and month, no event, own daily b2 fit); the masked energy is reconstructed with the baseline refitted without the
    masked records and compared with the measured energy. Window-cluster bootstrap of the aggregate bias.
Output: results/novelty.json, work/exceedance_curve.csv
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, time
from avail_core import *

OUT = {}
t0 = time.time()
yrs = [2021, 2022, 2023, 2024]
MON = x.t.dt.month.values
WET = np.isin(MON, [5, 6, 7, 8, 9, 10])

# ------------------------------------------------------------------ (A) exceedance curve
garr = np.maximum(GLEAK - G0, 0.0) / KWP
p = PB[MAIN]
TAU = np.geomspace(0.05, 20, 60)
UMK = np.unique(MKEY); MI = np.searchsorted(UMK, MKEY)
# per-month numerators (sum p 1[g > tau]) and denominators: the bootstrap only re-weights months
NUM = np.zeros((len(UMK), len(TAU))); DEN = np.bincount(MI, weights=p, minlength=len(UMK))
for j, tau in enumerate(TAU):
    NUM[:, j] = np.bincount(MI, weights=p * (garr > tau), minlength=len(UMK))
MYR = (UMK // 12).astype(int); MMO = (UMK % 12).astype(int); MMO[MMO == 0] = 12; MYR[(UMK % 12) == 0] -= 1
MWET = np.isin(MMO, [5, 6, 7, 8, 9, 10])

def tau_at(L, target):
    """Smallest tolerance with L0 <= target (log-log interpolation on the grid); None if never reached."""
    L = np.asarray(L, float)
    ok = np.where(L <= target)[0]
    if not len(ok): return None
    j = ok[0]
    if j == 0: return float(TAU[0])
    l1, l2 = np.log(max(L[j - 1], 1e-12)), np.log(max(L[j], 1e-12)); t1, t2 = np.log(TAU[j - 1]), np.log(TAU[j])
    return float(np.exp(t1 + (np.log(target) - l1) * (t2 - t1) / (l2 - l1))) if l2 != l1 else float(TAU[j])

def steepest(L):
    lL = np.log(np.maximum(L, 1e-6)); sl = np.diff(lL) / np.diff(np.log(TAU)); j = int(np.argmin(sl))
    return dict(tau=float(np.sqrt(TAU[j] * TAU[j + 1])), slope=float(sl[j]))

def curve(msel):
    return 100 * NUM[msel].sum(0) / DEN[msel].sum()

rg = np.random.default_rng(2001)
SUBSETS = {"all": np.ones(len(UMK), bool), **{str(y): MYR == y for y in yrs}, "wet": MWET, "dry": ~MWET,
           **{f"{y}|wet": (MYR == y) & MWET for y in yrs}, **{f"{y}|dry": (MYR == y) & ~MWET for y in yrs}}
ex = {}; rows = []
for lab, ms in SUBSETS.items():
    ii = np.where(ms)[0]
    if not len(ii): continue
    L = curve(ms)
    B = []
    for _ in range(2000):
        jj = rg.choice(ii, len(ii))
        B.append(100 * NUM[jj].sum(0) / DEN[jj].sum())
    B = np.array(B)
    t1 = [tau_at(b, 1.0) for b in B]; t01 = [tau_at(b, 0.1) for b in B]
    q = lambda v: [float(np.nanpercentile(np.array([np.nan if u is None else u for u in v], float), 2.5)),
                   float(np.nanpercentile(np.array([np.nan if u is None else u for u in v], float), 97.5))]
    ex[lab] = dict(n_months=int(len(ii)), tau_L1pct=tau_at(L, 1.0), tau_L1pct_ci=q(t1), tau_L0p1pct=tau_at(L, 0.1), tau_L0p1pct_ci=q(t01),
                   steepest=steepest(L), L_at={f"{t:g}": float(np.interp(np.log(t), np.log(TAU), L)) for t in (0.5, 1.0, 1.23, 2.0, 3.0, 5.0)})
    for j, tau in enumerate(TAU):
        rows.append(dict(subset=lab, tau=tau, L0=L[j], lo=float(np.percentile(B[:, j], 2.5)), hi=float(np.percentile(B[:, j], 97.5))))
cv = pd.DataFrame(rows)
# forward check: tolerance for L0 = 1 % estimated on earlier years, energy share in the next year
fw = []
for tr, te in [([2021], 2022), ([2021, 2022], 2023), ([2021, 2022, 2023], 2024), ([2023], 2024)]:
    ms = np.isin(MYR, tr); tau1 = tau_at(curve(ms), 1.0); Lte = curve(MYR == te)
    L_te = float(np.exp(np.interp(np.log(tau1), np.log(TAU), np.log(np.maximum(Lte, 1e-9)))))
    fw.append(dict(train=tr, test=te, tau_L1pct_train=tau1, L0_test_at_train_tau=L_te, tau_L1pct_test=tau_at(Lte, 1.0)))
# common-season sensitivity (sixteenth review): only the calendar months observed in every year 2021-2024, (i) energy-weighted as above and
# (ii) with every calendar month weighted equally (mean of the monthly L0), so that the seasonal composition is identical in every year
COMMON_M = sorted(set.intersection(*[set(MMO[(MYR == y) & (DEN > 0)]) for y in yrs]))
def curve_eq(msel):
    ii = np.where(msel)[0]; mm = MMO[ii]
    return 100 * np.mean([NUM[ii][mm == m].sum(0) / DEN[ii][mm == m].sum() for m in np.unique(mm)], axis=0)
rgc = np.random.default_rng(2002); common = {}
for y in yrs + ["all"]:
    ms = np.isin(MMO, COMMON_M) & ((MYR == y) if y != "all" else np.isin(MYR, yrs))
    ii = np.where(ms)[0]
    B = []
    for _ in range(2000):                     # calendar-month block bootstrap of the energy-weighted curve, as for Table S29
        jj = rgc.choice(ii, len(ii)); B.append(tau_at(100 * NUM[jj].sum(0) / DEN[jj].sum(), 1.0))
    B = np.array([np.nan if v is None else v for v in B], float)
    common[str(y)] = dict(n_months=int(len(ii)),
                          energy_weighted=dict(tau_L1pct=tau_at(curve(ms), 1.0), tau_L1pct_ci=[float(np.nanpercentile(B, 2.5)), float(np.nanpercentile(B, 97.5))]),
                          equal_month=dict(tau_L1pct=tau_at(curve_eq(ms), 1.0)))
fwc = []
for tr, te in [([2021], 2022), ([2021, 2022], 2023), ([2021, 2022, 2023], 2024), ([2023], 2024)]:
    tau1 = tau_at(curve(np.isin(MYR, tr) & np.isin(MMO, COMMON_M)), 1.0); Lte = curve((MYR == te) & np.isin(MMO, COMMON_M))
    fwc.append(dict(train=tr, test=te, tau_L1pct_train=tau1,
                    L0_test_at_train_tau=float(np.exp(np.interp(np.log(tau1), np.log(TAU), np.log(np.maximum(Lte, 1e-9)))))))
print("A common", COMMON_M, {k: (round(v["energy_weighted"]["tau_L1pct"], 2), round(v["equal_month"]["tau_L1pct"], 2)) for k, v in common.items()}, fwc)
# dynamic switching simulator at every tolerance (continuous with hysteresis, delay 0 and 1 step; start-up test)
dyn = {}
for lab, mode, dd, hy in [("continuous_d0", 0, 0, HYST), ("continuous_d1", 0, 1, HYST), ("continuous_nohyst_d0", 0, 0, 1.0), ("startup_d1", 1, 1, 1.0)]:
    Ls = np.array([loss(sim(garr, tau, tau / hy, mode, dd, DAY, p)) for tau in TAU])
    dyn[lab] = dict(tau_L1pct=tau_at(Ls, 1.0), tau_L0p1pct=tau_at(Ls, 0.1),
                    ratio_to_static={f"{t:g}": float(np.interp(np.log(t), np.log(TAU), Ls) / max(np.interp(np.log(t), np.log(TAU), curve(SUBSETS["all"])), 1e-12))
                                     for t in (0.5, 1.0, 1.23, 2.0)})
    cv = pd.concat([cv, pd.DataFrame(dict(subset="dynamic_" + lab, tau=TAU, L0=Ls, lo=np.nan, hi=np.nan))])
cv.to_csv(os.path.join(W, "exceedance_curve.csv"), index=False)
cv.to_csv(os.path.join(R, "exceedance_curve.csv"), index=False)        # aggregated curves only; shipped with results/
# architectures: static L0(tau_b) against the simulated loss (beta = 1)
av = load_json("availability.json")["architectures"]
Lall = curve(SUBSETS["all"])
arch = {k: dict(tau_b=v["tau_b"], mode=v["mode"], simulated=v["loss_all"],
                static_L0=float(np.exp(np.interp(np.log(v["tau_b"]), np.log(TAU), np.log(np.maximum(Lall, 1e-9))))))
        for k, v in av.items() if v["tau_b"] > 0}
OUT["exceedance"] = dict(definition="L0(tau) = sum p 1[g > tau] / sum p; g = G_arr/P_obs with G_arr = max(G_leak - G0, 0) (Section 3.2), p = b2 available power per kWp",
                         seasons=dict(wet="May-Oct", dry="Nov-Apr"), bootstrap="calendar-month blocks, 2,000 resamples",
                         subsets=ex, forward=fw, dynamic=dyn, architectures=arch,
                         common_season=dict(months=[int(m) for m in COMMON_M], by_year=common, forward=fwc,
                                            note="calendar months observed in every year 2021-2024; equal_month = mean of monthly L0 over those months"))
print("A", round(time.time() - t0), {k: (round(v["tau_L1pct"] or -1, 2), round(v["tau_L0p1pct"] or -1, 2)) for k, v in ex.items() if "|" not in k})
print("A fw", fw); print("A dyn", {k: (v["tau_L1pct"], v["tau_L0p1pct"]) for k, v in dyn.items()})

# ------------------------------------------------------------------ (C) humidity memory: direct model comparison
h = pd.read_csv(os.path.join(W, "hourly_g.csv"), parse_dates=["t"], index_col="t")
h = h[(h.index.year >= 2021) & (h.index.year <= 2024)].copy()
e = load_era5(); rhE = e.RH.clip(upper=100)
mt = pd.read_csv(os.path.join(W, "ext_metar.csv"), parse_dates=["t_utc"]).set_index("t_utc").sort_index()
mt.index = mt.index + pd.Timedelta(hours=7)                          # as in s15
rhM = mt.RH.resample("1h").mean().interpolate(limit=3).clip(upper=100)
TM = [3, 6, 12, 24, 48, 168]
for lab, src in [("E", rhE), ("M", rhM.interpolate(limit=24))]:
    h[f"{lab}_now"] = src.reindex(h.index)
    for t_ in TM:
        h[f"{lab}_{t_}"] = src.ewm(alpha=1 - np.exp(-1 / t_), adjust=False).mean().reindex(h.index)
        h[f"{lab}_up_{t_}"] = (h[f"{lab}_now"] - h[f"{lab}_{t_}"]).clip(lower=0)
h["ssrd_k"] = h.ssrd / 1000
_doy = 2 * np.pi * h.index.dayofyear.values / 365.25
h["s1"], h["c1"], h["s2"], h["c2"] = np.sin(_doy), np.cos(_doy), np.sin(2 * _doy), np.cos(2 * _doy)
h = h.dropna(subset=["lg", "t2m", "ws10", "tcc", "ssrd_k"] + [f"{s}_{t}" for s in "EM" for t in TM] + ["E_now", "M_now"])
h["wk"] = h.index.isocalendar().year.values * 100 + h.index.isocalendar().week.values
M0 = "lg ~ C(hr) + s1 + c1 + s2 + c2 + t2m + ws10 + tcc + ssrd_k"     # season as two annual harmonics (some years lack months)
def forms(s, tm):
    return {"M0": M0, "M1": M0 + f" + {s}_now", "M2": M0 + f" + {s}_now + {s}_{tm}", "M3": M0 + f" + {s}_now + {s}_{tm} + {s}_up_{tm}",
            "M2_history_only": M0 + f" + {s}_{tm}"}
def r2(y, q): y = np.asarray(y); q = np.asarray(q); return float(1 - np.sum((y - q) ** 2) / np.sum((y - y.mean()) ** 2))
def select_tm(tr, s):
    sc = {}
    for t_ in TM:
        f = forms(s, t_)["M2"]
        sc[t_] = np.mean([r2(tr[tr.yr == y].lg, smf.ols(f, tr[tr.yr != y]).fit().predict(tr[tr.yr == y])) for y in sorted(tr.yr.unique())])
    return int(max(sc, key=sc.get)), {int(k): float(v) for k, v in sc.items()}
def paired(df, a, b, nb=2000, seed=2003):
    """Paired weekly-block bootstrap of (model b - model a) in MAE, RMSE (negative = b better) and R2 (positive = b better)."""
    rg_ = np.random.default_rng(seed); g = df.groupby("wk").indices; keys = np.array(list(g))
    ya = df.lg.values; pa = df[a].values; pb = df[b].values
    def met(ii):
        y = ya[ii]; ea = pa[ii] - y; eb = pb[ii] - y; sst = np.sum((y - y.mean()) ** 2)
        return [np.mean(np.abs(eb)) - np.mean(np.abs(ea)), np.sqrt(np.mean(eb ** 2)) - np.sqrt(np.mean(ea ** 2)), (np.sum(ea ** 2) - np.sum(eb ** 2)) / sst]
    pt = met(np.arange(len(df))); bs = np.array([met(np.concatenate([g[k] for k in rg_.choice(keys, len(keys))])) for _ in range(nb)])
    ci = lambda j: [float(np.percentile(bs[:, j], 2.5)), float(np.percentile(bs[:, j], 97.5))]
    return dict(dMAE=float(pt[0]), dMAE_ci=ci(0), dRMSE=float(pt[1]), dRMSE_ci=ci(1), dR2=float(pt[2]), dR2_ci=ci(2),
                share_boot_b_better_R2=float((bs[:, 2] > 0).mean()))
MC = {}
for s, name in [("E", "ERA5"), ("M", "METAR")]:
    res = {}
    # forward holdout 2024
    tr, te = h[h.yr <= 2023], h[h.yr == 2024].copy(); tm, sc = select_tm(tr, s)
    for k, f in forms(s, tm).items(): te[k] = smf.ols(f, tr).fit().predict(te)
    fwd = dict(t_m_selected=tm, inner_scores=sc, n_hours=int(len(te)),
               r2={k: r2(te.lg, te[k]) for k in forms(s, tm)}, mae={k: float(np.mean(np.abs(te[k] - te.lg))) for k in forms(s, tm)},
               M1_vs_M0=paired(te, "M0", "M1"), M2_vs_M1=paired(te, "M1", "M2"), M3_vs_M2=paired(te, "M2", "M3"),
               history_only_vs_M1=paired(te, "M1", "M2_history_only"))
    # leave-one-year-out out-of-fold predictions
    oof = []
    for y in sorted(h.yr.unique()):
        tr, te = h[h.yr != y], h[h.yr == y].copy(); tm_y, _ = select_tm(tr, s)
        for k, f in forms(s, tm_y).items(): te[k] = smf.ols(f, tr).fit().predict(te)
        te["tm"] = tm_y; oof.append(te)
    oof = pd.concat(oof)
    loyo = dict(t_m_by_fold={int(y): int(g.tm.iloc[0]) for y, g in oof.groupby("yr")}, n_hours=int(len(oof)),
                r2={k: r2(oof.lg, oof[k]) for k in ["M0", "M1", "M2", "M3", "M2_history_only"]},
                r2_by_year={int(y): {k: r2(g.lg, g[k]) for k in ["M1", "M2"]} for y, g in oof.groupby("yr")},
                M1_vs_M0=paired(oof, "M0", "M1"), M2_vs_M1=paired(oof, "M1", "M2"), M3_vs_M2=paired(oof, "M2", "M3"),
                history_only_vs_M1=paired(oof, "M1", "M2_history_only"))
    res = dict(forward_2024=fwd, loyo=loyo)
    # wetting versus drying at similar current RH (ERA5 / METAR), t_m = 12 h
    w = h[(h[f"{s}_now"] >= 80) & (h[f"{s}_now"] < 95)].copy(); dlt = w[f"{s}_now"] - w[f"{s}_12"]
    w = w[(dlt >= 3) | (dlt <= -3)].copy(); w["drying"] = (dlt.loc[w.index] <= -3).astype(int)
    w["rhbin"] = (w[f"{s}_now"] // 2.5).astype(int)
    hrs = w.groupby("hr").drying.agg(["sum", "count"]); keep = hrs[(hrs["sum"] >= 10) & (hrs["count"] - hrs["sum"] >= 10)].index   # phase is almost collinear with hour: only overlapping hours
    w = w[w.hr.isin(keep)]
    m = smf.ols("lg ~ drying + C(rhbin) + C(hr) + s1 + c1 + C(yr) + t2m + ws10 + tcc + ssrd_k", w).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(w.index.normalize())[0]})
    res["wetting_vs_drying"] = dict(rh_range=[80, 95], delta_threshold=3, note="wetting occurs mostly at night and drying in daytime; only hours with >= 10 hours of each phase are used", t_m=12, n_wetting=int((w.drying == 0).sum()), n_drying=int(w.drying.sum()),
                                    hours_used=[int(v) for v in keep], factor_drying_vs_wetting=float(np.exp(m.params["drying"])),
                                    ci=[float(np.exp(v)) for v in m.conf_int().loc["drying"]], p=float(m.pvalues["drying"]),
                                    mean_current_RH=dict(wetting=float(w[w.drying == 0][f"{s}_now"].mean()), drying=float(w[w.drying == 1][f"{s}_now"].mean())))
    MC[name] = res
    print("C", name, round(time.time() - t0), {k: round(v, 3) for k, v in fwd["r2"].items()}, fwd["M2_vs_M1"]["dR2"], fwd["M2_vs_M1"]["dR2_ci"],
          {k: round(v, 3) for k, v in loyo["r2"].items()}, res["wetting_vs_drying"]["factor_drying_vs_wetting"], res["wetting_vs_drying"]["ci"])
OUT["memory_comparison"] = dict(models=dict(M0="hour + two annual harmonics + t2m + wind + cloud + solar (no humidity)", M1="M0 + current RH",
                                            M2="M1 + RH_tm (memory)", M3="M2 + max(RH - RH_tm, 0) (wetting asymmetry)",
                                            M2_history_only="M0 + RH_tm without current RH"),
                                t_m_candidates_h=TM, bootstrap="paired, weekly blocks of the test hours, 2,000 resamples", results=MC)

# ------------------------------------------------------------------ (E) artificial event masking
evm = (cls_trip | cls_gate).values
# event windows: runs of consecutive event records within a day
xd = x[["t", "day", "hh", "yr", "Pac", "I", "ErrNo"]].copy(); xd["mon"] = x.t.dt.month; xd["ev"] = evm
xd["run"] = ((xd.ev != xd.ev.shift()) | (xd.day != xd.day.shift())).cumsum()
win = xd[xd.ev].groupby("run").agg(day=("day", "first"), h0=("hh", "first"), h1=("hh", "last"), yr=("yr", "first"), mon=("mon", "first"), n=("t", "size"))
win["h1"] = win.h1 + 5 / 60
win["kind"] = [("trip" if (xd.loc[xd.run == r, "ErrNo"] == 3501).any() else "gate") for r in win.index]
# matched normal days: no event record, only normal codes, own b2 fit, >= 120 records
dayinfo = xd.groupby("day").agg(nev=("ev", "sum"), nrec=("t", "size"), abn=("ErrNo", lambda s: int((~s.isin([0, 3601])).sum())),
                                yr=("yr", "first"), mon=("mon", "first"))
midr = x[(x.hh >= 10) & (x.hh < 14) & (x.I > 600) & x.ErrNo.isin([0, 3601]) & (x.Pac > 1)]
kd_own = midr.groupby("day").apply(lambda s: s.Pac.values / (s.I.values / 1000)).rename("k")
okday = dayinfo[(dayinfo.nev == 0) & (dayinfo.abn == 0) & (dayinfo.nrec >= 120)].index
okday = [d_ for d_ in okday if d_ in kd_own.index and len(kd_own[d_]) >= 6]
okdf = dayinfo.loc[okday]
kd_all = midr.assign(k=midr.Pac / (midr.I / 1000)).groupby("day").k
kmed = kd_all.median(); kq95 = kd_all.quantile(0.95)
grp = {d_: g for d_, g in x[x.day.isin(okday)].groupby("day")}
rgm = np.random.default_rng(2005); recs = []
for wi, wr in win.iterrows():
    cand = okdf[(okdf.yr == wr.yr) & (okdf.mon == wr.mon)].index
    if not len(cand): continue
    for d_ in rgm.choice(cand, min(15, len(cand)), replace=False):
        g = grp[d_]; msk = (g.hh >= wr.h0) & (g.hh < wr.h1)
        if not msk.any(): continue
        fit = g[~msk & (g.hh >= 10) & (g.hh < 14) & (g.I > 600) & (g.Pac > 1)]; kk = fit.Pac / (fit.I / 1000)
        nb_ = kmed[(kmed.index >= d_ - pd.Timedelta(days=7)) & (kmed.index <= d_ + pd.Timedelta(days=7)) & (kmed.index != d_)]
        nb1 = kq95[(kq95.index >= d_ - pd.Timedelta(days=7)) & (kq95.index <= d_ + pd.Timedelta(days=7)) & (kq95.index != d_)]
        k2 = kk.median() if len(kk) >= 6 else nb_.median(); k1 = kk.quantile(0.95) if len(kk) >= 6 else nb1.median()
        Ii = g.I[msk].clip(lower=0)
        recs.append(dict(win=wi, kind=wr.kind, evday=wr.day, day=d_, yr=int(wr.yr), h0=float(wr.h0), n=int(msk.sum()), E_act=float(g.Pac[msk].sum() * 5 / 60),
                         E_b2=float((k2 * Ii / 1000).sum() * 5 / 60), E_b1=float((k1 * Ii / 1000).sum() * 5 / 60), E_b3=float(g.P_b3[msk].sum() * 5 / 60),
                         refit_own=bool(len(kk) >= 6)))
mk = pd.DataFrame(recs)
# one row per event window: mean over its matched normal days. The bootstrap cluster is the date of the EVENT (sixteenth review: the
# earlier version clustered on the first matched normal day); a second bootstrap clusters the window x normal-day rows on the matched normal
# day, because one normal day can serve several events.
wm = mk.groupby("win").agg(kind=("kind", "first"), yr=("yr", "first"), h0=("h0", "first"), evday=("evday", "first"),
                           E_act=("E_act", "mean"), E_b1=("E_b1", "mean"), E_b2=("E_b2", "mean"), E_b3=("E_b3", "mean"))
wm["cell"] = wm.kind + np.where(wm.h0 < 8, "|before_08h", "|from_08h")
mk["cell"] = mk.win.map(wm.cell); mk["wgt"] = 1.0 / mk.win.map(mk.groupby("win").size())
CELLS = ["trip|before_08h", "trip|from_08h", "gate|before_08h", "gate|from_08h"]
NB = 2000
def ratio_bias(E, A): return E.sum() / A.sum() - 1
def boot_index(keys_arr, rg_):
    cl = pd.Series(np.arange(len(keys_arr))).groupby(keys_arr).indices; keys = list(cl)
    return [np.concatenate([cl[keys[k]] for k in rg_.integers(0, len(keys), len(keys))]) for _ in range(NB)]
BI_EV = boot_index(wm.evday.values, np.random.default_rng(2007))           # event-date clusters (window rows)
BI_ND = boot_index(mk.day.values, np.random.default_rng(2008))             # matched-normal-day clusters (window x day rows)
def agg_bias(sel_w, sel_m):
    out_ = {}
    dw = wm[sel_w]
    for b in ["b1", "b2", "b3"]:
        pt = ratio_bias(dw[f"E_{b}"].values, dw.E_act.values)
        Ew, Aw = wm[f"E_{b}"].values, wm.E_act.values
        Em, Am = (mk[f"E_{b}"] * mk.wgt).values, (mk.E_act * mk.wgt).values
        be = [ratio_bias(Ew[ii[sel_w[ii]]], Aw[ii[sel_w[ii]]]) for ii in BI_EV if sel_w[ii].any()]
        bn = [ratio_bias(Em[ii[sel_m[ii]]], Am[ii[sel_m[ii]]]) for ii in BI_ND if sel_m[ii].any()]
        out_[b] = dict(bias_pct=float(100 * pt), ci=[float(100 * np.percentile(be, 2.5)), float(100 * np.percentile(be, 97.5))],
                       ci_normal_day_clusters=[float(100 * np.percentile(bn, 2.5)), float(100 * np.percentile(bn, 97.5))],
                       n_windows=int(len(dw)), n_event_days=int(dw.evday.nunique()))
    return out_
ALLW = np.ones(len(wm), bool); ALLM = np.ones(len(mk), bool)
ev_main = load_json("availability.json")["event_attributed_loss"]
masking = dict(n_windows=int(len(win)), n_windows_matched=int(wm.shape[0]), n_masked_day_windows=int(len(mk)),
               n_event_days=int(wm.evday.nunique()), n_normal_days=int(mk.day.nunique()),
               normal_day_reuse=dict(mean=float(mk.groupby("day").win.nunique().mean()), max=int(mk.groupby("day").win.nunique().max())),
               share_refit_own=float(mk.refit_own.mean()), E_act_kWh_mean_window=float(wm.E_act.mean()),
               all=agg_bias(ALLW, ALLM),
               by_kind={k: agg_bias((wm.kind == k).values, (mk.kind == k).values) for k in ["trip", "gate"]},
               by_start={"before_08h": agg_bias((wm.h0 < 8).values, (mk.h0 < 8).values), "from_08h": agg_bias((wm.h0 >= 8).values, (mk.h0 >= 8).values)},
               by_cell={c: agg_bias((wm.cell == c).values, (mk.cell == c).values) for c in CELLS},
               by_year={int(y): agg_bias((wm.yr == y).values, (mk.yr == y).values) for y in sorted(wm.yr.unique())})

# step-level correction of the available power (sixteenth review): P_corr(t) = P_b(t) / (1 + b_c) for every event record t, with b_c the
# masking bias of the record's window stratum c; loss = sum max(P_corr - P_ac, 0) dt / E_actual. Strata: one pooled bias; trip vs gate;
# trip/gate x window start before/from 08:00. Intervals: event-date cluster bootstrap of the biases (the event records themselves are fixed).
E_ACT = float(x.Pac.sum() * 5 / 60)
ev_rows = np.where(evm)[0]
ev_run = xd.run.values[ev_rows]
ev_kind = win.kind.reindex(ev_run).values; ev_h0 = win.h0.reindex(ev_run).values
ev_cell = np.array([f"{k}|{'before_08h' if h < 8 else 'from_08h'}" for k, h in zip(ev_kind, ev_h0)])
PAC_EV = x.Pac.values[ev_rows]
def corr_loss(b, bias_of_record):
    P = x[f"P_{b}"].values[ev_rows] / (1 + bias_of_record)
    return float(100 * np.sum(np.clip(P - PAC_EV, 0, None)) * 5 / 60 / E_ACT)
STRATA = {"pooled": lambda: np.zeros(len(ev_rows), int), "kind": lambda: (ev_kind == "gate").astype(int),
          "kind_x_start": lambda: np.array([CELLS.index(c) for c in ev_cell])}
GROUPS = {"pooled": [ALLW], "kind": [(wm.kind == "trip").values, (wm.kind == "gate").values], "kind_x_start": [(wm.cell == c).values for c in CELLS]}
corr = {}
for b in ["b1", "b2", "b3"]:
    L0_ = ev_main[b]["pct_of_actual"]
    assert abs(corr_loss(b, np.zeros(len(ev_rows))) - L0_) < 1e-9, "uncorrected step-level loss must reproduce availability.json"
    corr[b] = dict(event_loss_pct=L0_)
    for sname, gidx in STRATA.items():
        gi = gidx(); sels = GROUPS[sname]
        bpt = np.array([ratio_bias(wm[f"E_{b}"].values[s], wm.E_act.values[s]) for s in sels])
        pt = corr_loss(b, bpt[gi])
        bs = []
        for ii in BI_EV:
            bb_ = []
            for s in sels:
                jj = ii[s[ii]]
                bb_.append(ratio_bias(wm[f"E_{b}"].values[jj], wm.E_act.values[jj]) if len(jj) else 0.0)
            bs.append(corr_loss(b, np.array(bb_)[gi]))
        corr[b][sname] = dict(biases_pct=[float(100 * v) for v in bpt], corrected_loss_pct=pt,
                              ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                              simple_ratio_loss_pct=float(L0_ / (1 + bpt[0])) if sname == "pooled" else None)
masking["step_corrected"] = corr
masking["strata_order"] = dict(kind=["trip", "gate"], kind_x_start=CELLS)
masking["event_records_by_cell"] = {c: int((ev_cell == c).sum()) for c in CELLS}
OUT["masking"] = masking
print("E", round(time.time() - t0), masking["n_windows"], masking["n_windows_matched"], masking["n_event_days"], masking["n_normal_days"], masking["normal_day_reuse"],
      {b: (round(v["bias_pct"], 1), [round(c, 1) for c in v["ci"]], [round(c, 1) for c in v["ci_normal_day_clusters"]]) for b, v in masking["all"].items()},
      {k: round(v["b2"]["bias_pct"], 1) for k, v in masking["by_cell"].items()})
print("E corr", {b: {s: (round(v["corrected_loss_pct"], 3), [round(c, 3) for c in v["ci"]]) for s, v in d.items() if isinstance(v, dict)} for b, d in corr.items()})
save_json(OUT, "novelty.json")
