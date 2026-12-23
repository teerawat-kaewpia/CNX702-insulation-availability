"""s17 - Cross-plant benchmarking with free open data (fifth internal review). No open data set with inverter R_iso time series exists
(Table S19), so two partial benchmarks are made; neither is a validation of the full framework.

(A) Module-level wet/dry insulation (PLOS ONE 2022, flooded thin-film PV plant, Thailand; 14 modules, paired dry and wet R_iso):
    moisture activation ratio MAR = R_dry/R_wet = G_wet/G_dry; heterogeneity of the wet (and moisture-activated) conductance among modules,
    expressed as the symmetric-Dirichlet concentration alpha that matches the observed variance of the shares (method of moments),
    compared with the alpha range assumed in the conserving model (0.1-100).
(B) Start-up behaviour of two 50 kW string inverters (Huawei SUN2000, Romania, 5-min status, Open-Meteo humidity): per day, the duration of
    the morning start sequence (first non-idle status to first grid connection) and whether the 5-min sampling caught the
    'detecting insulation resistance' status. Both are related to the dawn humidity memory RH_tau (exponential smoothing of hourly RH,
    value at 05:00 local, tau = 1-48 h) with month and dawn-irradiance controls; fitted at one site and tested at the other.
Inputs: work/ext_plos_flood.csv, work/ext_romania_5min.csv, work/ext_romania_hourly.csv (from s17a). Output: results/benchmark.json
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
from common import *

OUT = {}
# ------------------------------------------------------------------ (A) PLOS ONE flood data
p = pd.read_csv(os.path.join(W, "ext_plos_flood.csv"))
p["G_dry"] = 1 / p.R_dry_MOhm; p["G_wet"] = 1 / p.R_wet_MOhm; p["dG"] = p.G_wet - p.G_dry; p["MAR"] = p.R_dry_MOhm / p.R_wet_MOhm
def alpha_mom(g):
    w = np.asarray(g) / np.sum(g); K = len(w); v = np.var(w, ddof=1)
    return float(((K - 1) / (K * K * v) - 1) / K), float(w.max()), float(np.sort(w)[::-1][:3].sum())
rng = np.random.default_rng(17)
def alpha_boot(col, nb=2000):
    a = []
    for _ in range(nb):
        s = p[col].values[rng.integers(0, len(p), len(p))]
        if np.var(s / s.sum(), ddof=1) > 0: a.append(alpha_mom(s)[0])
    return [float(np.percentile(a, 5)), float(np.percentile(a, 95))]
def conc(g):
    """Dimensionless concentration of the shares (sixth review): HHI, normalised HHI, effective number and its fraction of K."""
    w = np.asarray(g, float) / np.sum(g); K = len(w); hhi = float(np.sum(w * w))
    return dict(K=K, HHI=hhi, HHI_norm=float((hhi - 1 / K) / (1 - 1 / K)), N_eff=float(1 / hhi), f_eff=float(1 / hhi / K))
rng_c = np.random.default_rng(23)
def conc_boot(col, nb=2000):
    f = [conc(p[col].values[rng_c.integers(0, len(p), len(p))])["f_eff"] for _ in range(nb)]
    return [float(np.percentile(f, 5)), float(np.percentile(f, 95))]
OUT["plos_flood"] = dict(
    n_modules=int(len(p)), share_wet_lower=float((p.R_wet_MOhm < p.R_dry_MOhm).mean()),
    MAR_median=float(p.MAR.median()), MAR_range=[float(p.MAR.min()), float(p.MAR.max())], log10_MAR_median=float(np.log10(p.MAR).median()),
    R_dry_median_MOhm=float(p.R_dry_MOhm.median()), R_wet_median_MOhm=float(p.R_wet_MOhm.median()),
    G_wet_max_over_min=float(p.G_wet.max() / p.G_wet.min()), G_dry_max_over_min=float(p.G_dry.max() / p.G_dry.min()),
    alpha_wet=dict(zip(["alpha", "max_share", "top3_share"], alpha_mom(p.G_wet))), alpha_wet_ci90=alpha_boot("G_wet"),
    alpha_moisture=dict(zip(["alpha", "max_share", "top3_share"], alpha_mom(p.dG))), alpha_moisture_ci90=alpha_boot("dG"),
    alpha_dry=dict(zip(["alpha", "max_share", "top3_share"], alpha_mom(p.G_dry))),
    spearman_dry_wet=float(p.R_dry_MOhm.corr(p.R_wet_MOhm, method="spearman")),
    concentration={c: conc(p[col]) for c, col in [("wet", "G_wet"), ("moisture", "dG"), ("dry", "G_dry")]},
    concentration_ci90={c: conc_boot(col) for c, col in [("wet", "G_wet"), ("moisture", "dG")]},
    # concentration of the conserving-model prior (K = 117 units): f_eff implied by the expected HHI, 1/(K E[HHI]) with
    # E[HHI] = (alpha+1)/(K alpha+1), and the expected f_eff itself, E[1/(K HHI)], by Monte Carlo (they differ: E[1/X] != 1/E[X])
    prior_f_eff_from_EHHI_K117={str(a): float((117 * a + 1) / (117 * (a + 1))) for a in [0.1, 0.3, 1, 3, 10, 100]},
    prior_E_f_eff_K117_mc={str(a): float(np.mean([1 / (117 * np.sum(w * w)) for w in np.random.default_rng(29).dirichlet(np.full(117, a), 4000)]))
                           for a in [0.1, 0.3, 1, 3, 10, 100]},
    selection_note="the 14 modules were selected to span the observed dry-resistance range of 716 tested modules, not sampled randomly",
    source="Supporting data S2 (data of Fig 9), PLOS ONE 17(9): e0274839, 2022, doi 10.1371/journal.pone.0274839")
print("A", {k: v for k, v in OUT["plos_flood"].items() if k != "source"})

# ------------------------------------------------------------------ (B) Romania start-up sequence vs dawn humidity memory
d = pd.read_csv(os.path.join(W, "ext_romania_5min.csv")); d["t"] = pd.to_datetime(d.t_local, errors="coerce"); d = d.dropna(subset=["t"])
d["day"] = d.t.dt.normalize(); d["hh"] = d.t.dt.hour + d.t.dt.minute / 60
h = pd.read_csv(os.path.join(W, "ext_romania_hourly.csv")); h["t"] = pd.to_datetime(h.datetime_local.str[:19])
h["tu"] = pd.to_datetime(h.datetime_utc)
clock = {}
IDLE = {"Standby: no sunlight"}
TAUS = [1, 3, 6, 12, 24, 48]
days = []
for site, g in d[(d.hh >= 3) & (d.hh < 13)].groupby("site"):
    # The humidity memory is computed on the UTC hourly series (a regular 1-h grid, so tau is in true hours across daylight-saving
    # changes) and then looked up at local clock times; the local-time index is used only for the dawn window and the 05:00 reference.
    hu = h[h.site == site].sort_values("tu").drop_duplicates("tu").set_index("tu")
    grid = pd.date_range(hu.index.min(), hu.index.max(), freq="h")
    rh_u = hu.humidity_pct.reindex(grid).interpolate(limit=3)
    loc2utc = hu.reset_index().drop_duplicates("t", keep="first").set_index("t").tu
    rht = {tau: pd.Series(rh_u.ewm(alpha=1 - np.exp(-1 / tau), adjust=False).mean().reindex(loc2utc.values).values, index=loc2utc.index)
           for tau in TAUS}
    hs = h[h.site == site].set_index("t").sort_index(); hs = hs[~hs.index.duplicated(keep="first")]
    rh = hs.humidity_pct
    clock[site] = dict(utc_hours=int(len(grid)), utc_hours_missing=int(len(grid) - len(hu)), duplicated_local_hours=int(h[h.site == site].t.duplicated().sum()),
                       local_hours_skipped=int(len(pd.date_range(hs.index.min(), hs.index.max(), freq="h")) - len(hs)))
    for day, gg in g.groupby("day"):
        act = gg[~gg.status.isin(IDLE)]; con = gg[gg.status == "Connected to grid"]
        if act.empty or con.empty: continue
        t_wake, t_con = act.t.min(), con.t.min()
        if t_con < t_wake: continue
        ref = day + pd.Timedelta(hours=5)
        if ref not in rh.index: continue
        win = hs.loc[t_wake.floor("h"):t_wake.floor("h") + pd.Timedelta(hours=2)]
        row = dict(site=site, day=day, month=day.month, delay_min=(t_con - t_wake).total_seconds() / 60,
                   ins=int((gg.status == "Standby: detecting insulation resistance").any()), ghi_dawn=float(win.ghi_wm2.mean()),
                   cloud_dawn=float(win.cloud_cover_pct.mean()), precip_prev=float(hs.precip_mm.loc[day - pd.Timedelta(hours=19):ref].sum()))
        for tau in TAUS: row[f"RH_{tau}"] = float(rht[tau].loc[ref])
        # sunrise-relative reference (sixth review): local clock time includes DST, so 05:00 is not a fixed distance from sunrise.
        # The file's hourly solar elevation is clipped at 0, so sunrise is resolved only to the hour: the start of the hour before the first
        # record with positive elevation (05-07 h local). RH_12 is taken one hour earlier.
        el = hs.solar_elevation_deg.loc[day:day + pd.Timedelta(hours=12)].dropna()
        up = el[el > 0]
        if len(up) and up.index[0] - pd.Timedelta(hours=1) in el.index:
            t1 = up.index[0]; e1 = el.loc[t1]; e0 = el.loc[t1 - pd.Timedelta(hours=1)]
            t_sr = t1 - pd.Timedelta(hours=float(e1 / (e1 - e0))) if e1 > e0 else t1
            r_sr = (t_sr - pd.Timedelta(hours=1)).floor("h")
            row["sunrise_h"] = (t_sr - day).total_seconds() / 3600
            row["RH_12_sr"] = float(rht[12].loc[r_sr]) if r_sr in rht[12].index else np.nan
        days.append(row)
dd = pd.DataFrame(days).dropna()
dd["ldelay"] = np.log(dd.delay_min + 5)
dd["ms"] = np.sin(2 * np.pi * dd.month / 12); dd["mc"] = np.cos(2 * np.pi * dd.month / 12)
def r2(y, yh): return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))
res = {"n_days": {s: int((dd.site == s).sum()) for s in dd.site.unique()},
       "ins_days": {s: int(dd[dd.site == s].ins.sum()) for s in dd.site.unique()},
       "delay_median_min": {s: float(dd[dd.site == s].delay_min.median()) for s in dd.site.unique()}}
ctrl = "ms + mc + ghi_dawn + cloud_dawn"
prof = {}
for tau in TAUS:
    e = {}
    m_all = smf.ols(f"ldelay ~ RH_{tau} + C(site) + {ctrl}", dd).fit()
    e["delay_coef_per10pct"] = float(10 * m_all.params[f"RH_{tau}"]); e["delay_p"] = float(m_all.pvalues[f"RH_{tau}"])
    e["delay_factor_per10pct"] = float(np.exp(10 * m_all.params[f"RH_{tau}"]))
    cs = {}
    for tr, te in [("site_a", "site_b"), ("site_b", "site_a")]:
        a = dd[dd.site == tr]; b = dd[dd.site == te]
        mh = smf.ols(f"ldelay ~ RH_{tau} + {ctrl}", a).fit(); m0 = smf.ols(f"ldelay ~ {ctrl}", a).fit()
        cs[f"{tr}->{te}"] = dict(r2_with_rh=r2(b.ldelay, mh.predict(b)), r2_controls_only=r2(b.ldelay, m0.predict(b)))
        try:
            lg = smf.logit(f"ins ~ RH_{tau} + ms + mc", a).fit(disp=0)
            cs[f"{tr}->{te}"]["ins_auc"] = float(roc_auc_score(b.ins, lg.predict(b)))
        except Exception:
            cs[f"{tr}->{te}"]["ins_auc"] = None
    e["cross_site"] = cs
    try:
        lg = smf.logit(f"ins ~ RH_{tau} + C(site) + ms + mc", dd).fit(disp=0)
        e["ins_OR_per10pct"] = float(np.exp(10 * lg.params[f"RH_{tau}"])); e["ins_p"] = float(lg.pvalues[f"RH_{tau}"])
    except Exception:
        e["ins_OR_per10pct"] = None; e["ins_p"] = None
    prof[tau] = e
res["by_tau"] = prof
res["best_tau_delay"] = int(min(prof, key=lambda k: prof[k]["delay_p"]))
res["cross_site_note"] = ("strict zero-shot transfer: the model fitted at the training site, intercept included, predicts the test site "
                          "without any test-site adaptation")

# --- temporal dependence (sixth review): Newey-West HAC and a moving-block bootstrap of days, tau = 12 h
base_D = 20.0
def minutes(coef10): return float((base_D + 5) * np.exp(coef10) - (base_D + 5))
dd = dd.sort_values(["site", "day"]).reset_index(drop=True)
dep = {}
for tau in TAUS:
    m_h = smf.ols(f"ldelay ~ RH_{tau} + C(site) + {ctrl}", dd).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    lo, hi = m_h.conf_int().loc[f"RH_{tau}"]
    dep[str(tau)] = dict(hac_p=float(m_h.pvalues[f"RH_{tau}"]), hac_ci95_factor=[float(np.exp(10 * lo)), float(np.exp(10 * hi))],
                         per_site_hac={s: (lambda m: dict(factor=float(np.exp(10 * m.params[f"RH_{tau}"])), p=float(m.pvalues[f"RH_{tau}"])))(
                             smf.ols(f"ldelay ~ RH_{tau} + {ctrl}", dd[dd.site == s]).fit(cov_type="HAC", cov_kwds={"maxlags": 7}))
                             for s in ["site_a", "site_b"]})
rng_b = np.random.default_rng(31); L = 14; coefs = []
blocks = {s: [g.index.values[i:i + L] for i in range(0, len(g) - L + 1)] for s, g in dd.groupby("site")}
for _ in range(2000):
    idx = []
    for s, g in dd.groupby("site"):
        bl = blocks[s]; nb = int(np.ceil(len(g) / L))
        idx.extend(np.concatenate([bl[j] for j in rng_b.integers(0, len(bl), nb)])[:len(g)])
    bs = dd.loc[idx]
    coefs.append(10 * smf.ols(f"ldelay ~ RH_12 + C(site) + {ctrl}", bs).fit().params["RH_12"])
coefs = np.array(coefs)
c12 = 10 * smf.ols(f"ldelay ~ RH_12 + C(site) + {ctrl}", dd).fit().params["RH_12"]
dep["12"]["block_bootstrap"] = dict(block_days=L, n_boot=2000, ci95_factor=[float(np.exp(np.percentile(coefs, 2.5))), float(np.exp(np.percentile(coefs, 97.5)))],
                                    share_coef_le0=float((coefs <= 0).mean()))
dep["12"]["effect_minutes_at_20min"] = minutes(c12)
dep["12"]["effect_minutes_ci95_hac"] = [minutes(np.log(f)) for f in dep["12"]["hac_ci95_factor"]]
dep["12"]["effect_minutes_ci95_block"] = [minutes(np.log(f)) for f in dep["12"]["block_bootstrap"]["ci95_factor"]]
res["temporal_dependence"] = dep
# --- sunrise-relative humidity reference (DST / season), tau = 12 h
ds = dd.dropna(subset=["RH_12_sr"])
m_sr = smf.ols(f"ldelay ~ RH_12_sr + C(site) + {ctrl}", ds).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
lo, hi = m_sr.conf_int().loc["RH_12_sr"]
res["sunrise_reference"] = dict(n=int(len(ds)), factor=float(np.exp(10 * m_sr.params["RH_12_sr"])), hac_p=float(m_sr.pvalues["RH_12_sr"]),
                                hac_ci95_factor=[float(np.exp(10 * lo)), float(np.exp(10 * hi))],
                                sunrise_local_h_range=[float(ds.sunrise_h.min()), float(ds.sunrise_h.max())],
                                ins_auc_within=float(roc_auc_score(ds.ins, smf.logit("ins ~ RH_12_sr + C(site) + ms + mc", ds).fit(disp=0).predict(ds))))
res["clock"] = ("5-min status: local clock time including daylight saving (EET/EEST); hourly weather: UTC and local. The humidity memory is "
                "computed on the UTC hourly series and read at local times.")
res["clock_audit"] = clock
# continuity of the moving blocks: 14 consecutive daily observations; calendar span of each block
span = []
for s, g in dd.groupby("site"):
    dy = g.day.values
    span += [int((dy[i + L - 1] - dy[i]) / np.timedelta64(1, "D")) + 1 for i in range(0, len(g) - L + 1)]
span = np.array(span)
res["temporal_dependence"]["12"]["block_span_days"] = dict(median=float(np.median(span)), share_exactly_14=float((span == L).mean()),
                                                           q95=float(np.quantile(span, 0.95)), max=int(span.max()))
res["source"] = ("Two-Site Solar PV Inverter & Weather Dataset (Romania), Linca, Rebedea, Ruseti, Dascalu, v1.0.0, 2026, CC-BY-4.0, "
                 "https://github.com/upb-nlp/PV-Generation-Dataset")
OUT["romania_startup"] = res
print("B", {k: v for k, v in res.items() if k not in ("by_tau", "source")})
for tau, e in prof.items():
    print(tau, round(e["delay_factor_per10pct"], 3), round(e["delay_p"], 4), e["ins_OR_per10pct"], e["ins_p"], {k: {kk: (round(vv, 3) if vv is not None else None) for kk, vv in v.items()} for k, v in e["cross_site"].items()})
save_json(OUT, "benchmark.json")
