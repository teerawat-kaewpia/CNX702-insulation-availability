"""s08 - Insulation tolerance law and architecture counterfactuals.

A DC block of size P_b [kWp] watched by one insulation monitor with trip resistance R_b [kOhm] is
offline whenever its leakage conductance exceeds 1000/R_b [uS]. With wet leakage proportional to
capacity (G_arr = g * P_b, beta = 1) this happens when the site's specific conductance g(t) exceeds the
block's insulation tolerance  tau_b = 1000 / (R_b * P_b)  [uS/kWp]  (inverter-internal G0 neglected,
<0.3 % of 1000/R_b for every case below). The insulation-gated energy loss is then a single site curve
L(tau) = sum_t p(t) 1[g(t) > tau] / sum_t p(t), with p(t) the available specific power (kW/kWp).
Hysteresis: a block that tripped reconnects only when g < tau * R_b/R_b,clear (R_clear/R_trip = 1.3/1.16
from s04, i.e. the reconnection level), evaluated on the 5-min sequence of each day.

Validation: the as-operated plant (P = logged kWp, R = trip level) is simulated and compared with
the observed trip and gate energy loss (s04). Sensitivity: beta = 0.5 (G_arr scales with sqrt(P)).
Projection: ageing multiplies g by (1+r)^n, r = humidity-conditioned growth (s06) and the raw
wet-dawn growth (s06) as an upper case.
Outputs: results/design.json, work/tolerance_curve.csv
"""
import numpy as np, pandas as pd
from common import *

thr = load_json("thresholds.json"); mm = load_json("moisture_memory.json"); el = load_json("energy_loss.json")
R_TRIP = thr["trip_3501_1min"]["riso_onset_minute_median"]   # 1.16 kOhm (tripping minute)
R_CLEAR = thr["trip_3501_1min"]["riso_clear_minute_median"]  # 1.30 kOhm (reconnection)
HYST = R_CLEAR / R_TRIP
d = attach_capacity(load_inv5())
G5 = load_G5()
x = d.set_index("t").join(G5, how="inner").reset_index()
x = x[(x.t >= "2020-12-17") & x.Riso.between(0.1, 1000) & (x.kWp_log > 0)].copy()
dt = pd.read_csv(os.path.join(W, "day_table.csv"), parse_dates=["day"], index_col="day")
x["day"] = x.t.dt.normalize()
k = dt.k_d.reindex(pd.date_range(dt.index.min(), dt.index.max())).rolling(15, center=True, min_periods=3).median()
x = x.merge(dt.k_d.rename("k_d"), left_on="day", right_index=True, how="left").merge(k.rename("k_s"), left_on="day", right_index=True, how="left")
x["p"] = (x.k_d.fillna(x.k_s) / x.kWp_log) * x.G.clip(lower=0) / 1000  # available kW per kWp connected
x = x[x.p.notna()]
x["g"] = (x.Gleak - 0.0) / x.kWp_log  # uS per kWp (G0 kept inside: conservative)
x["yr"] = x.t.dt.year
x = x.sort_values("t").reset_index(drop=True)

def sim_offline(gseq, tau, hyst, day):
    """vectorised per-day hysteresis: offline from first exceedance of tau until g < tau/hyst"""
    off = np.zeros(len(gseq), bool)
    on_th, off_th = tau, tau / hyst
    state = False; prev_day = None
    for i in range(len(gseq)):
        if day[i] != prev_day: state = False; prev_day = day[i]
        gi = gseq[i]
        if not state and gi > on_th: state = True
        elif state and gi < off_th: state = False
        off[i] = state
    return off

def sim_startgate(gseq, tau, day, pseq):
    """start-up insulation test only (typical transformerless string inverter, IEC 62109-2 4.8.2):
    each day the inverter stays off until the first daylight step with g < tau, then runs all day
    (in operation it is protected by residual-current monitoring, not by the Riso threshold)."""
    off = np.zeros(len(gseq), bool); started = False; prev_day = None
    for i in range(len(gseq)):
        if day[i] != prev_day: started = False; prev_day = day[i]
        if not started and pseq[i] > 0.0 and gseq[i] < tau: started = True
        off[i] = not started
    return off

g = x.g.values; p = x.p.values; dd = x.day.values.astype("datetime64[D]").astype(np.int64)
taus = np.round(np.geomspace(0.05, 20, 60), 4)
rows = []
for tau in taus:
    off = sim_offline(g, tau, HYST, dd)
    for yr in [2021, 2022, 2023, 2024, "all"]:
        m = np.ones(len(x), bool) if yr == "all" else (x.yr.values == yr)
        rows.append(dict(tau=tau, year=yr, loss_pct=100 * np.sum(p[m] * off[m]) / np.sum(p[m]),
                         offline_daylight_pct=100 * np.mean(off[m][p[m] > 0.02])))
    offs = sim_startgate(g, tau, dd, p)
    for yr in [2021, 2022, 2023, 2024, "all"]:
        m = np.ones(len(x), bool) if yr == "all" else (x.yr.values == yr)
        rows[-5 + [2021, 2022, 2023, 2024, "all"].index(yr)]["loss_pct_startgate"] = 100 * np.sum(p[m] * offs[m]) / np.sum(p[m])
tc = pd.DataFrame(rows); tc.to_csv(os.path.join(W, "tolerance_curve.csv"), index=False)

def loss_at(tau, yr="all", grow=1.0):
    off = sim_offline(g * grow, tau, HYST, dd)
    m = np.ones(len(x), bool) if yr == "all" else (x.yr.values == yr)
    return float(100 * np.sum(p[m] * off[m]) / np.sum(p[m]))

arch = {"central_702kWp_IMD": dict(P=702.0, R=R_TRIP),
        "central_570kWp_IMD": dict(P=570.0, R=R_TRIP),
        "central_480kWp_IMD": dict(P=480.0, R=R_TRIP),
        "per_array_78kWp_IMD": dict(P=78.0, R=R_TRIP),
        "string_100kW_TL_IEC62109": dict(P=100.0, R=1000.0 / 30.0),
        "string_50kW_TL_IEC62109": dict(P=50.0, R=1000.0 / 30.0),
        "string_25kW_TL_IEC62109": dict(P=25.0, R=1000.0 / 30.0),
        "residential_5kW_TL_IEC62109": dict(P=5.0, R=600.0 / 30.0)}
A = {}
for k_, a in arch.items():
    tau = 1000.0 / (a["R"] * a["P"])
    offs = sim_startgate(g, tau, dd, p)
    A[k_] = dict(P_kWp=a["P"], R_kohm=a["R"], tau_uS_per_kWp=tau,
                 loss_pct={str(y): loss_at(tau, y) for y in [2021, 2022, 2023, 2024, "all"]},
                 loss_pct_startgate={str(y): float(100 * np.sum((p * offs)[(x.yr.values == y) if y != "all" else slice(None)]) /
                                                  np.sum(p[(x.yr.values == y) if y != "all" else slice(None)])) for y in [2021, 2022, 2023, 2024, "all"]})
# validation on the as-operated plant: block = connected kWp of that step
tau_t = 1000.0 / (R_TRIP * x.kWp_log.values)
off = np.zeros(len(x), bool); state = False; prev = None
for i in range(len(x)):
    if dd[i] != prev: state = False; prev = dd[i]
    if not state and g[i] > tau_t[i]: state = True
    elif state and g[i] < tau_t[i] / HYST: state = False
    off[i] = state
x["off_sim"] = off
E_avail = np.sum(x.p * x.kWp_log) * 5 / 60
sim_loss = float(np.sum(x.p * x.kWp_log * off) * 5 / 60)
obs = el["lost_MWh"]["trip"] * 1000 + el["lost_MWh"].get("gate", 0) * 1000
trip_obs = (x.ErrNo == 3501) | ((x.Pac < 1) & (x.p > 0.02) & (x.Riso < 1.5 * R_CLEAR) & (x.t < x.groupby("day").t.transform(lambda s: s[x.loc[s.index, "Pac"] > 1].min() if (x.loc[s.index, "Pac"] > 1).any() else s.max())))
both = off & trip_obs.values
V = dict(sim_lost_kWh=sim_loss, obs_trip_plus_gate_kWh=obs, ratio_sim_obs=sim_loss / obs if obs else None,
         sim_offline_steps=int(off.sum()), obs_offline_steps=int(trip_obs.sum()), overlap_steps=int(both.sum()),
         precision=float(both.sum() / max(off.sum(), 1)), recall=float(both.sum() / max(trip_obs.sum(), 1)),
         E_avail_MWh=E_avail / 1000)
# beta = 0.5 sensitivity for the architecture comparison (scale from the observed capacity)
B05 = {}
for k_, a in arch.items():
    gb = x.Gleak.values * (a["P"] / x.kWp_log.values) ** 0.5   # block conductance uS
    offb = (sim_startgate(gb, 1000.0 / a["R"], dd, p) if "string" in k_ or "residential" in k_ else sim_offline(gb, 1000.0 / a["R"], HYST, dd))
    B05[k_] = float(100 * np.sum(p * offb) / np.sum(p))
# projection: central 702 vs string 100 kW over n years of ageing
r_lo = mm["humidity_conditioned_growth_pct_per_yr"] / 100; r_hi = mm["wet_dawn_trend_2020_2024"]["pct_per_yr"] / 100
proj = {}
base = 2024
x24 = x.yr.values == 2024
for name in ["central_702kWp_IMD", "central_480kWp_IMD", "string_100kW_TL_IEC62109", "per_array_78kWp_IMD"]:
    tau = A[name]["tau_uS_per_kWp"]; proj[name] = {}
    for lab, r in [("r_low", r_lo), ("r_high", r_hi)]:
        proj[name][lab] = {}
        for n in [0, 2, 4, 6, 8, 10]:
            offn = (sim_startgate(g * (1 + r) ** n, tau, dd, p) if "string" in name else sim_offline(g * (1 + r) ** n, tau, HYST, dd))
            proj[name][lab][base + n] = float(100 * np.sum(p[x24] * offn[x24]) / np.sum(p[x24]))
# capacity decision for the central inverter: delivered energy E(P) relative to 702 kWp lossless
cap_dec = {}
for lab, r in [("now_2024", 0.0), ("r_low_+6y", (1 + r_lo) ** 6 - 1), ("r_high_+6y", (1 + r_hi) ** 6 - 1)]:
    cap_dec[lab] = {}
    for P in [78, 156, 234, 312, 390, 468, 546, 624, 702]:
        tau = 1000.0 / (R_TRIP * P)
        offP = sim_offline(g * (1 + r), tau, HYST, dd)
        L = float(np.sum(p[x24] * offP[x24]) / np.sum(p[x24]))
        cap_dec[lab][P] = dict(loss_pct=100 * L, delivered_rel_702=P / 702 * (1 - L))
out = dict(R_trip=R_TRIP, R_clear=R_CLEAR, hysteresis_ratio=HYST, n_steps=int(len(x)), n_days=int(x.day.nunique()),
           architectures=A, beta05_loss_pct_all=B05, validation=V, projection=proj, growth_rates=dict(r_low=r_lo, r_high=r_hi),
           capacity_decision=cap_dec,
           g_quantiles_daylight={str(q): float(np.quantile(g[p > 0.02], q)) for q in [0.5, 0.9, 0.95, 0.99, 0.999]})
save_json(out, "design.json")
import json; print(json.dumps(out, indent=1, default=str)[:7000])
