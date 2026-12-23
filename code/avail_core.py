"""avail_core - shared data preparation, baselines and simulator for s12/s13 (split from s12, no change in logic)."""
import numpy as np, pandas as pd
from numba import njit
from common import *

rng = np.random.default_rng(1202)
thr = load_json("thresholds.json"); cond = load_json("conductance.json"); rob = load_json("robustness.json"); mm = load_json("moisture_memory.json")
R_T = thr["trip_3501_1min"]["riso_onset_minute_median"]; R_C = thr["trip_3501_1min"]["riso_clear_minute_median"]; HYST = R_C / R_T
R_GATE = thr["R_trip_kohm"]          # 1.30 kOhm, as used in s04 for dew-gated starts
G0 = cond["G0_uS"]
R_TL = 1100.0 / 30.0                 # IEC 62109-2 minimum for 1100 V class string inverters (SMA STP CORE2 datasheet: 36 kOhm)
GAMMA = -0.004

# ------------------------------------------------------------------ data
d = attach_capacity(load_inv5())
I5 = load_G5().rename("I")
x = d.set_index("t").join(I5, how="inner").reset_index()
x = x[(x.t >= "2020-12-17") & x.Riso.between(0.1, 1000) & (x.kWp_log > 0)].copy().sort_values("t").reset_index(drop=True)
x["day"] = x.t.dt.normalize(); x["hh"] = x.t.dt.hour + x.t.dt.minute / 60; x["yr"] = x.t.dt.year
e = load_era5()[["t2m", "ws10"]]
e5 = e.resample("5min").interpolate()
x = x.merge(e5, left_on="t", right_index=True, how="left")
x["t2m"] = x.t2m.ffill().bfill(); x["ws10"] = x.ws10.ffill().bfill()
Ip = x.I.clip(lower=0)
normal = x.ErrNo.isin([0, 3601]) & (x.Pac > 1)
# b1/b2: daily ratios at midday
mid = x[normal & (x.hh >= 10) & (x.hh < 14) & (x.I > 600)].copy(); mid["k"] = mid.Pac / (mid.I / 1000)
for lab, q in [("b1", 0.95), ("b2", 0.50)]:
    kd = mid.groupby("day").k.agg(lambda s: s.quantile(q) if len(s) >= 6 else np.nan)
    ks = kd.reindex(pd.date_range(kd.index.min(), kd.index.max())).rolling(15, center=True, min_periods=3).median()
    k = x.day.map(kd).fillna(x.day.map(ks))
    x["P_" + lab] = k * Ip / 1000
# b3: temperature-corrected, monthly k per capacity level
Tc = x.t2m + Ip / (25.0 + 6.84 * x.ws10)
f = (Ip / 1000) * (1 + GAMMA * (Tc - 25))
x["f3"] = f; x["mon"] = x.t.dt.to_period("M")
sel = normal & (x.I > 300)
k3 = (x[sel].Pac / x[sel].f3).groupby([x[sel].mon, x[sel].kWp_log]).median().rename("k3")
x = x.merge(k3, left_on=["mon", "kWp_log"], right_index=True, how="left")
x["k3"] = x.k3.fillna(x.groupby("kWp_log").k3.transform("median"))
PMAX = float(x.Pac.quantile(0.999))
x["P_b3"] = np.minimum(x.k3 * x.f3, PMAX).clip(lower=0)
BASE = ["b1", "b2", "b3"]
MAIN = "b2"   # daily median ratio: lowest error and bias on normal operation (see baseline_accuracy)
x = x.dropna(subset=["P_" + b for b in BASE]).reset_index(drop=True)
normal = x.ErrNo.isin([0, 3601]) & (x.Pac > 1) & (x.I > 50)
out = {"R_trip": R_T, "R_clear": R_C, "hyst": HYST, "R_TL": R_TL, "G0": G0, "main_baseline": MAIN, "P_max_kW": PMAX, "n_steps": int(len(x)), "n_days": int(x.day.nunique())}

# baseline accuracy on normal operation
acc = {}
for b in BASE:
    for lab, m in [("all_normal", normal), ("outside_10_14h", normal & ((x.hh < 10) | (x.hh >= 14)))]:
        r = x[m]; err = r["P_" + b] - r.Pac
        acc[f"{b}|{lab}"] = dict(MAE=float(err.abs().mean()), RMSE=float(np.sqrt((err ** 2).mean())),
                                 nRMSE_pct=float(100 * np.sqrt((err ** 2).mean()) / r.Pac.mean()), MBE=float(err.mean()),
                                 MBE_pct=float(100 * err.mean() / r.Pac.mean()), n=int(len(r)))
out["baseline_accuracy"] = acc

# event-attributed loss per baseline (same classification as s04)
first_on = x[x.Pac > 1].groupby("day").t.min()
mornmin = x[(x.hh >= 4) & (x.hh < 10)].groupby("day").Riso.min()
x["t_on"] = x.day.map(first_on); x["rmorn"] = x.day.map(mornmin)
pre = x.t < x.t_on.fillna(x.day + pd.Timedelta(days=1))
cls_trip = (x.ErrNo == 3501) & (x.I > 20)
cls_gate = pre & (x.rmorn < 1.5 * R_GATE) & x.ErrNo.isin([0, 3601]) & (x.I > 20) & ~cls_trip
E_act = float(x.Pac.sum() * 5 / 60)
ev = {}
for b in BASE:
    sh = (x["P_" + b] - x.Pac).clip(lower=0) * 5 / 60
    ev[b] = dict(trip_kWh=float(sh[cls_trip].sum()), gate_kWh=float(sh[cls_gate].sum()),
                 total_kWh=float(sh[cls_trip | cls_gate].sum()), pct_of_actual=float(100 * sh[cls_trip | cls_gate].sum() / E_act),
                 by_year_pct={int(y): float(100 * sh[(cls_trip | cls_gate) & (x.yr == y)].sum() / (x.Pac[x.yr == y].sum() * 5 / 60)) for y in range(2021, 2025)})
out["E_actual_MWh"] = E_act / 1000; out["event_attributed_loss"] = ev
out["E_by_year_MWh"] = {int(y): float(x.Pac[x.yr == y].sum() * 5 / 60 / 1000) for y in range(2021, 2025)}
out["days_by_year"] = {int(y): int(x.day[x.yr == y].nunique()) for y in range(2021, 2025)}
out["event_kWh_by_year_main"] = {int(y): dict(trip=float(((x["P_" + MAIN] - x.Pac).clip(lower=0) * 5 / 60)[cls_trip & (x.yr == y)].sum()),
                                           gate=float(((x["P_" + MAIN] - x.Pac).clip(lower=0) * 5 / 60)[cls_gate & (x.yr == y)].sum())) for y in range(2021, 2025)}
out["time_tripped_pct_by_year"] = {int(y): float(100 * (x.ErrNo[x.yr == y] == 3501).mean()) for y in range(2021, 2025)}

# ------------------------------------------------------------------ simulator
# the switching kernels live in sim_kernels.py (unit-tested in tests/); SIMOPT selects the sensitivity variants (defaults = original logic)
from sim_kernels import sim_core, sys_num_core, block_maps_core, elapsed_steps, wilson, SIMOPT, SIMOPT_DEFAULT, opts
EL = elapsed_steps(x.t.values)
def sim(Gb, Gt, Gc, mode, dsteps, day, p, el=None):
    el = (EL if len(Gb) == len(EL) else np.ones(len(Gb), np.int64)) if el is None else el
    return sim_core(np.asarray(Gb, float), float(Gt), float(Gc), int(mode), int(dsteps), day, np.asarray(p, float), el, *opts())

DAY = x.day.values.astype("datetime64[D]").astype(np.int64)
KWP = x.kWp_log.values.astype(float); GLEAK = x.Gleak.values.astype(float)
YR = x.yr.values; MKEY = (x.t.dt.year * 12 + x.t.dt.month).values
UM = np.unique(MKEY); MIDX = np.searchsorted(UM, MKEY)
PB = {b: (x["P_" + b].values / KWP) for b in BASE}

def block_G(P_b, beta, G0s, G0b, F=1.0):
    return G0b + np.maximum(GLEAK - G0s, 0.0) * F * (P_b / KWP) ** beta

def arch_off(a, beta=1.0, G0s=G0, F=1.0, base=MAIN):
    P_b = a["P"] if "P" in a else a["Pac"] * a["ILR"]
    G0b = G0s if a["G0b"] == "G0" else a["G0b"]
    Gb = block_G(P_b, beta, G0s, G0b, F)
    Gt = 1000.0 / a["R"]; Gc = 1000.0 / (a["R"] * a.get("h", HYST))
    return sim(Gb, Gt, Gc, a["mode"], a["d"], DAY, PB[base])

def loss(off, base=MAIN, mask=None):
    p = PB[base]
    if mask is None: return float(100 * np.sum(p * off) / np.sum(p))
    return float(100 * np.sum(p[mask] * off[mask]) / np.sum(p[mask]))

ARCH = {
    "central_702":       dict(P=702.0, R=R_T, mode=0, G0b="G0", d=0, label="Central inverter, 702 kWp (as built)"),
    "central_480":       dict(P=480.0, R=R_T, mode=0, G0b="G0", d=0, label="Central inverter, 480 kWp"),
    "central_per_array": dict(P=78.0, R=R_T, mode=0, G0b="G0", d=0, label="Central-type monitor per 78 kWp array"),
    "string_100":        dict(Pac=100.0, ILR=1.2, R=R_TL, mode=1, G0b=0.0, d=1, label="Transformerless string, 100 kW AC"),
    "string_50":         dict(Pac=50.0, ILR=1.2, R=R_TL, mode=1, G0b=0.0, d=1, label="Transformerless string, 50 kW AC"),
    "string_25":         dict(Pac=25.0, ILR=1.2, R=R_TL, mode=1, G0b=0.0, d=1, label="Transformerless string, 25 kW AC"),
    "string_100_cont":   dict(Pac=100.0, ILR=1.2, R=R_TL, mode=0, G0b=0.0, d=1, label="Transformerless string, 100 kW AC, continuous R_iso check"),
    "residential_5":     dict(Pac=5.0, ILR=1.2, R=600.0 / 30.0, mode=1, G0b=0.0, d=1, label="Transformerless, 5 kW AC (600 V)"),
}
