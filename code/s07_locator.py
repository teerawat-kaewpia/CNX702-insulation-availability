"""s07 - Where along the strings does the moisture-activated leakage sit?

The 2024 1-min log has the PV+ and PV- to earth voltages. For purely resistive leakage the array
floats so that sum_i c_i (s_i - s*) = 0, where s in [0,1] is the electrical position from the
negative pole and c_i are leakage conductances: the earth-potential point s* is the conductance-
weighted centroid of the leakage, and lambda = V+PE / (V+PE - V-PE) = 1 - s*.
Two-component mixing: G_total = G_d + G_w, G_d = dry-state conductance (median of the driest decile,
centroid s_d from lambda in that decile), G_w = G_total - G_d the moisture-activated part with an unknown
centroid s_w:  s* = (G_d s_d + G_w s_w) / G_total. s_w is fitted by least squares over operating
minutes with G_w > 0, with a day-block bootstrap CI. Operating minutes only (Pac > 20 kW, Vpv > 300 V).
Outputs: results/locator.json, work/locator_bins.csv
"""
import numpy as np, pandas as pd
from common import *

rng = np.random.default_rng(3)
l = pd.read_csv(os.path.join(W, "inv1c_2024.csv.gz"), parse_dates=["t"])
l = l[(l.t >= "2024-01-25") & (l.Pac > 20) & (l.Vpv > 300) & l.Riso.between(0.1, 1000)].copy()
l["lam"] = l.VposPE / (l.VposPE - l.VnegPE); l["s"] = 1 - l.lam
l["closure"] = (l.VposPE - l.VnegPE) / l.Vpv
l["G"] = 1000 / l.Riso
dry = l[l.G <= l.G.quantile(0.10)]
G_d = float(dry.G.median()); s_d = float(dry.s.median())
w = l[l.G > 2 * G_d].copy(); w["Gw"] = w.G - G_d
y = w.s * w.G - G_d * s_d  # = Gw * s_w
s_w = float(np.sum(w.Gw * y) / np.sum(w.Gw ** 2))
days = w.t.dt.normalize(); idx = w.groupby(days).indices; keys = list(idx); bt = []
for _ in range(2000):
    ii = np.concatenate([idx[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
    bt.append(np.sum(w.Gw.values[ii] * y.values[ii]) / np.sum(w.Gw.values[ii] ** 2))
pred = (G_d * s_d + w.Gw * s_w) / w.G
bins = pd.cut(l.Riso, [0, 1.5, 3, 5, 10, 20, 45, 100, 200, 400, 1000])
tab = l.assign(pred=(G_d * s_d + (l.G - G_d).clip(lower=0) * s_w) / l.G.clip(lower=G_d)).groupby(bins, observed=True).agg(
    n=("s", "size"), s_med=("s", "median"), s_q25=("s", lambda v: v.quantile(.25)), s_q75=("s", lambda v: v.quantile(.75)),
    s_pred=("pred", "median"), riso_med=("Riso", "median"))
tab.index = tab.index.astype(str); tab.to_csv(os.path.join(W, "locator_bins.csv"))
out = dict(n_minutes=int(len(l)), n_days=int(l.t.dt.normalize().nunique()), closure_median=float(l.closure.median()),
           closure_iqr=[float(l.closure.quantile(.25)), float(l.closure.quantile(.75))],
           G_dry_uS=G_d, s_dry=s_d, s_wet_fit=s_w, s_wet_ci=[float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
           rmse_s_wetminutes=float(np.sqrt(np.mean((w.s - pred) ** 2))), r2_s_wetminutes=float(1 - np.sum((w.s - pred) ** 2) / np.sum((w.s - w.s.mean()) ** 2)),
           spearman_s_vs_logG=float(l.s.corr(np.log(l.G), method="spearman")),
           # an alternative explanation is a single discrete fault: then s* would jump, not drift
           s_by_month={int(k): float(v) for k, v in l.groupby(l.t.dt.month).s.median().items()},
           bins=tab.reset_index().to_dict("records"))
# negative-pole potential: share of string at negative potential to earth in wet vs dry minutes
out["share_string_below_earth_dry"] = float(dry.s.median()); out["share_string_below_earth_wet"] = float(l[l.Riso < 3].s.median())
save_json(out, "locator.json")
print({k: v for k, v in out.items() if k != "bins"}); print(tab.round(3).to_string())
