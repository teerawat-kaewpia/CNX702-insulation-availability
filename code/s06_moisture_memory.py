"""s06 - Moisture memory and the activation trend of wet leakage.

(1) Time constant: RH_tau = exponentially weighted RH with time constant tau (hours). For each tau,
    hourly log g ~ RH_tau + C(hour) + C(year) (no month FE, so the seasonal cycle must be explained by
    weather); R2 and leave-one-year-out R2 profiles over tau. Also a two-tau model (fast + slow).
(2) Activation trend 2020-2024 at comparable capacity: wet-season (Jul-Sep) dawn peak g and the
    humidity-conditioned g (residual of the best memory model at fixed RH_tau = 85 %); growth per
    year with calendar-month block bootstrap.
Outputs: results/moisture_memory.json
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from common import *

rng = np.random.default_rng(11)
h = pd.read_csv(os.path.join(W, "hourly_g.csv"), parse_dates=["t"], index_col="t")
e = load_era5()
rh = e.RH.clip(upper=100)
taus = [1, 3, 6, 12, 24, 48, 72, 120, 168, 240, 336, 504, 720]
prof = []
for tau in taus:
    a = 1 - np.exp(-1 / tau)
    h[f"RH_{tau}"] = rh.ewm(alpha=a, adjust=False).mean().reindex(h.index)
for tau in taus:
    c = f"RH_{tau}"
    m = smf.ols(f"lg ~ {c} + C(hr) + C(yr)", h).fit()
    oos = []
    for y in sorted(h.yr.unique()):
        tr, te = h[h.yr != y], h[h.yr == y]
        mm = smf.ols(f"lg ~ {c} + C(hr)", tr).fit(); pr = mm.predict(te)
        oos.append(1 - np.sum((te.lg - pr) ** 2) / np.sum((te.lg - te.lg.mean()) ** 2))
    prof.append(dict(tau_h=tau, r2=float(m.rsquared), slope=float(m.params[c]), loyo_r2_mean=float(np.mean(oos))))
pf = pd.DataFrame(prof); best = int(pf.loc[pf.r2.idxmax(), "tau_h"])
# two-tau: fast (<=12 h) + slow (>=48 h)
two = []
for tf in [1, 3, 6, 12]:
    for ts in [48, 72, 120, 168, 240, 336, 504, 720]:
        m = smf.ols(f"lg ~ RH_{tf} + RH_{ts} + C(hr) + C(yr)", h).fit()
        two.append(dict(tau_fast=tf, tau_slow=ts, r2=float(m.rsquared), b_fast=float(m.params[f"RH_{tf}"]), b_slow=float(m.params[f"RH_{ts}"])))
tw = pd.DataFrame(two).sort_values("r2", ascending=False)
bt = tw.iloc[0]
mbest = smf.ols(f"lg ~ RH_{int(bt.tau_fast)} + RH_{int(bt.tau_slow)} + C(hr) + C(yr)", h).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(h.index.normalize())[0]})
out = dict(profile=prof, best_single_tau_h=best, two_tau_best=bt.to_dict(), two_tau_top5=tw.head(5).to_dict("records"),
           two_tau_ci={k: [float(v) for v in mbest.conf_int().loc[k]] for k in [f"RH_{int(bt.tau_fast)}", f"RH_{int(bt.tau_slow)}"]},
           two_tau_r2=float(mbest.rsquared),
           year_effects={k: float(v) for k, v in mbest.params.items() if k.startswith("C(yr)")})
# elasticity: factor change in g per +10 % slow RH
out["factor_per_10pct_slowRH"] = float(np.exp(10 * bt.b_slow)); out["factor_per_10pct_fastRH"] = float(np.exp(10 * bt.b_fast))

# (2) activation trend 2020-2024
dg = pd.read_csv(os.path.join(W, "daily_g.csv"), parse_dates=["day"], index_col="day")
s = dg[dg.good & dg.moy.isin([7, 8, 9]) & (dg.yr >= 2020) & (dg.g_dawn > 0)]
def growth(s, col):
    g = growth_boot(s, col)   # common.py: same bootstrap (seed, 2,000 month-block resamples) as s11 and s13
    return dict(pct_per_yr=g["pct_per_yr"], ci=g["ci"], ci90=g["ci90"],
                n_days=int(len(s)), median_by_year={int(k): float(v) for k, v in s.groupby("yr")[col].median().items()})
out["wet_dawn_trend_2020_2024"] = growth(s, "g_dawn")
sd = dg[dg.good & dg.moy.isin([1, 2, 3]) & (dg.yr >= 2020) & (dg.g_aft > 0)]
out["dry_afternoon_trend_2020_2024"] = growth(sd, "g_aft")
# humidity-conditioned year effect (from the two-tau model, relative to 2021)
ye = {2021: 0.0}; ye.update({int(k.split("T.")[1].rstrip("]")): v for k, v in out["year_effects"].items()})
out["humidity_conditioned_factor_vs_2021"] = {k: float(np.exp(v)) for k, v in sorted(ye.items())}
yrs = np.array(sorted(ye)); vals = np.array([ye[k] for k in yrs])
out["humidity_conditioned_growth_pct_per_yr"] = float(100 * (np.exp(np.polyfit(yrs, vals, 1)[0]) - 1))
# warning onset: first day of each year with dawn Riso < 45 kOhm (data-availability flagged)
d = load_inv5()
w = d[(d.ErrNo == 3601)]
out["first_warning_date"] = str(w.t.min()); out["warning_days_by_year"] = {int(k): int(v) for k, v in w.groupby(w.t.dt.year).t.apply(lambda x: x.dt.normalize().nunique()).items()}
out["logged_days_by_year"] = {int(k): int(v) for k, v in d.groupby(d.t.dt.year).t.apply(lambda x: x.dt.normalize().nunique()).items()}
save_json(out, "moisture_memory.json")
import json; print(json.dumps({k: v for k, v in out.items() if k != "two_tau_top5"}, indent=1)[:5000])
