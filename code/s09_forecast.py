"""s09 - Evening early warning of a morning insulation trip.

Target: day D has an insulation trip (ErrNo 3501) between 04:00 and 11:00.
Predictors known at 21:00 on D-1: log median Riso 19-21 h (inverter), ERA5 RH_12h (12-h EWMA, s06),
dew-point depression and cloud cover at 21 h, wind, month (sin/cos), connected kWp (log), and whether
a trip happened on D-1. Models: (0) monthly climatology, (1) persistence, (2) logistic on Riso only,
(3) logistic on weather only, (4) full logistic. Leave-one-year-out over 2021-2024.
Metrics: ROC AUC, Brier skill score vs climatology, and the decision table at the threshold giving
80 % recall. Outputs: results/forecast.json
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from common import *

d = attach_capacity(load_inv5()); e = load_era5()
d["day"] = d.t.dt.normalize(); d["h"] = d.t.dt.hour
tgt = d[(d.h >= 4) & (d.h < 11)].groupby("day").ErrNo.apply(lambda s: int((s == 3501).any())).rename("y")
cover = d[(d.h >= 4) & (d.h < 11)].groupby("day").size().rename("n_morn")
eve = d[(d.h >= 19) & (d.h < 21) & d.Riso.between(0.1, 1000)].groupby("day").Riso.median().rename("riso_eve")
rh12 = e.RH.clip(upper=100).ewm(alpha=1 - np.exp(-1 / 12), adjust=False).mean()
w21 = pd.DataFrame({"rh12": rh12, "dpd": e.t2m - e.d2m, "tcc": e.tcc, "ws": e.ws10})
w21 = w21[w21.index.hour == 21]; w21.index = w21.index.normalize()
kwp = d.groupby("day").kWp_log.first()
X = pd.DataFrame({"riso_eve": eve, "kwp": kwp}).join(w21)
X.index = X.index + pd.Timedelta("1D")  # predictors of D-1 evening -> day D
X = X.join(tgt).join(cover)
X["y_prev"] = tgt.reindex(X.index - pd.Timedelta("1D")).values
X = X[(X.n_morn >= 60) & X.index.year.isin([2021, 2022, 2023, 2024])].dropna(subset=["riso_eve", "rh12", "dpd", "tcc", "ws", "kwp", "y"])
X["lr"] = np.log(X.riso_eve); X["lk"] = np.log(X.kwp.clip(lower=78))
X["ms"] = np.sin(2 * np.pi * X.index.month / 12); X["mc"] = np.cos(2 * np.pi * X.index.month / 12)
X["y_prev"] = X.y_prev.fillna(0)
X["yr"] = X.index.year
sets = {"riso_only": ["lr", "lk"], "weather_only": ["rh12", "dpd", "tcc", "ws", "ms", "mc", "lk"],
        "full": ["lr", "lk", "rh12", "dpd", "tcc", "ws", "ms", "mc", "y_prev"]}
pred = pd.DataFrame(index=X.index); pred["y"] = X.y; pred["riso_eve"] = X.riso_eve
for yr in sorted(X.yr.unique()):
    tr, te = X[X.yr != yr], X[X.yr == yr]
    clim = tr.groupby(tr.index.month).y.mean()
    pred.loc[te.index, "climatology"] = te.index.month.map(clim).fillna(tr.y.mean()).values
    pred.loc[te.index, "persistence"] = te.y_prev.values
    for k, cols in sets.items():
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(tr[cols], tr.y)
        pred.loc[te.index, k] = m.predict_proba(te[cols])[:, 1]
res = {}
bs_c = brier_score_loss(pred.y, pred.climatology)
for k in ["climatology", "persistence"] + list(sets):
    p = pred[k].astype(float)
    r = dict(auc=float(roc_auc_score(pred.y, p)), brier=float(brier_score_loss(pred.y, p.clip(0, 1))))
    r["bss_vs_clim"] = float(1 - r["brier"] / bs_c)
    if k not in ("climatology", "persistence"):
        th = np.quantile(p[pred.y == 1], 0.2)  # 80 % recall
        alarm = p >= th
        r.update(threshold_80recall=float(th), alarm_rate=float(alarm.mean()), precision=float(pred.y[alarm].mean()),
                 recall=float(alarm[pred.y == 1].mean()), false_alarms_per_month=float(((alarm) & (pred.y == 0)).sum() / (len(pred) / 30.4)))
    res[k] = r
res["by_year_auc_full"] = {int(y): float(roc_auc_score(g.y, g.full)) for y, g in pred.groupby(pred.index.year) if g.y.nunique() > 1}
res["n_days"] = int(len(pred)); res["n_trip_days"] = int(pred.y.sum()); res["base_rate"] = float(pred.y.mean())
# simple physical rule: alarm if evening Riso < R* (no model) - best single cut
cuts = np.geomspace(2, 200, 60); best = None
for c in cuts:
    a = X.riso_eve < c
    rec = a[X.y == 1].mean(); far = a[X.y == 0].mean()
    if rec >= 0.8 and (best is None or far < best[2]): best = (float(c), float(rec), float(far), float(X.y[a].mean()))
res["rule_evening_riso"] = dict(cut_kohm=best[0], recall=best[1], false_alarm_rate=best[2], precision=best[3]) if best else None
# rolling origin (operational): each month predicted by a model trained on the previous 365 days
roll = []
for mstart in pd.date_range("2022-01-01", "2024-12-01", freq="MS"):
    te = X[(X.index >= mstart) & (X.index < mstart + pd.offsets.MonthBegin(1))]
    tr = X[(X.index < mstart) & (X.index >= mstart - pd.Timedelta("365D"))]
    if len(te) == 0 or tr.y.nunique() < 2 or len(tr) < 120: continue
    clim = tr.groupby(tr.index.month).y.mean()
    for k, cols in [("full", sets["full"]), ("riso_only", sets["riso_only"])]:
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[cols], tr.y)
        pp = m.predict_proba(te[cols])[:, 1]
        roll += [dict(day=i, model=k, p=v, y=yy) for i, v, yy in zip(te.index, pp, te.y)]
    roll += [dict(day=i, model="climatology", p=float(clim.get(i.month, tr.y.mean())), y=yy) for i, yy in zip(te.index, te.y)]
rl = pd.DataFrame(roll); rl.to_csv(os.path.join(W, "forecast_rolling.csv"), index=False)
res["rolling_origin"] = {}
for k, g_ in rl.groupby("model"):
    res["rolling_origin"][k] = dict(n=int(len(g_)), auc=float(roc_auc_score(g_.y, g_.p)), brier=float(brier_score_loss(g_.y, g_.p)))
bc = res["rolling_origin"]["climatology"]["brier"]
for k in res["rolling_origin"]: res["rolling_origin"][k]["bss_vs_clim"] = 1 - res["rolling_origin"][k]["brier"] / bc
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[sets["full"]], X.y)
res["full_model_std_coefs"] = dict(zip(sets["full"], map(float, m[-1].coef_[0])))
pred.to_csv(os.path.join(W, "forecast_pred.csv"))
save_json(res, "forecast.json")
import json; print(json.dumps(res, indent=1))
