"""s04 - Identify the inverter's insulation thresholds from its own records, then classify
insulation-gated time and the energy it cost (2021-2024, where the on-site pyranometer exists).

Thresholds: onsets/clearances of the warning (ErrNo 3601) and of the trip (ErrNo 3501) in the
1-min 2024 log (Riso avg over the minute) and in the 5-min CSV era; bootstrap CIs over events.

Energy accounting, per 5-min daytime step (G > 20 W/m2):
  P_exp = k_d * G/1000, k_d = same-day P95 of Pac/(G/1000) over 10-14 h with G > 600 W/m2
          (if the day has no clear midday, the 15-day running median of k_d is used).
  Lost energy L = max(P_exp - Pac, 0) * 5/60 h, attributed to:
    'trip'      : ErrNo == 3501 (insulation failure, inverter disconnected)
    'gate'      : morning steps before the first grid connection when the morning's minimum
                  Riso is below 1.5 x R_trip and no other error is active (dew-gated start)
    'other_err' : other non-zero error codes with Pac < 1 kW
  Shortfall during normal operation (clipping, MPPT, model error) is not attributed.
Outputs: results/thresholds.json, results/energy_loss.json, work/day_table.csv
"""
import numpy as np, pandas as pd
from common import *

rng = np.random.default_rng(42)
def boot_ci(x, f=np.median, n=2000):
    x = np.asarray(x); x = x[np.isfinite(x)]
    if len(x) < 3: return [np.nan, np.nan]
    b = [f(rng.choice(x, len(x))) for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

def transitions(df, code, step):
    s = df.sort_values("t").reset_index(drop=True)
    cont = (s.t.diff() <= step * 1.2)
    a = (s.ErrNo == code)
    if code == 3601:   # warning: from / back to the no-error state only
        on = s[a & cont & (s.ErrNo.shift(1) == 0)]
        off = s[(s.ErrNo == 0) & a.shift(1, fill_value=False) & cont]
    else:              # trip: from any state (3501 usually follows an active 3601 warning)
        on = s[a & ~a.shift(1, fill_value=False) & cont]
        off = s[~a & a.shift(1, fill_value=False) & cont]
    prev = s.Riso.shift(1)
    return on, off, prev

out = {}
# ---- 1-min era (2024)
l1 = pd.read_csv(os.path.join(W, "inv1c_2024.csv.gz"), parse_dates=["t"]).drop_duplicates("t").sort_values("t")
l1 = l1[l1.t >= "2024-01-01"]
for code, name in [(3601, "warning_3601"), (3501, "trip_3501")]:
    on, off, prev = transitions(l1, code, pd.Timedelta("1min"))
    # Riso of the minute BEFORE onset is the last 'healthy' value; the onset minute's own average
    out[name + "_1min"] = dict(n_onsets=len(on), n_clear=len(off),
        riso_onset_minute_median=float(on.Riso.median()), riso_onset_minute_ci=boot_ci(on.Riso),
        riso_prev_minute_median=float(prev[on.index].median()) if len(on) else None,
        riso_clear_minute_median=float(off.Riso.median()) if len(off) else None, riso_clear_ci=boot_ci(off.Riso),
        riso_onset_q05_q95=[float(on.Riso.quantile(.05)), float(on.Riso.quantile(.95))] if len(on) else None)
# warning: max Riso seen while 3601 active / min Riso while inactive in steady state
act = l1[l1.ErrNo == 3601].Riso; ina = l1[l1.ErrNo == 0].Riso
out["warning_band_1min"] = dict(riso_max_while_active_q99=float(act.quantile(.99)), riso_min_while_clear_q01=float(ina.quantile(.01)))
# ---- 5-min CSV era
d = load_inv5(); d = attach_capacity(d)
c5 = d[d.src == "csv5"]
for code, name in [(3601, "warning_3601"), (3501, "trip_3501")]:
    on, off, prev = transitions(c5, code, pd.Timedelta("5min"))
    out[name + "_5min"] = dict(n_onsets=len(on), n_clear=len(off), riso_prev_step_median=float(prev[on.index].median()) if len(on) else None,
        riso_onset_median=float(on.Riso.median()) if len(on) else None, riso_clear_median=float(off.Riso.median()) if len(off) else None,
        onset_by_year={int(k): float(v) for k, v in on.groupby(on.t.dt.year).Riso.median().items()})
# empirical logistic-style curve P(code | Riso bin), all data
bins = [0, 0.8, 1.0, 1.2, 1.5, 2, 3, 5, 10, 20, 30, 40, 45, 50, 55, 60, 80, 100, 1e5]
d["rb"] = pd.cut(d.Riso, bins)
curve = d.groupby("rb", observed=True).agg(n=("ErrNo", "size"), p3601=("ErrNo", lambda s: float((s == 3601).mean())),
                                          p3501=("ErrNo", lambda s: float((s == 3501).mean())))
curve.index = curve.index.astype(str); out["prob_curve"] = curve.reset_index().to_dict("records")
# trip level: bracketed by the last healthy minute (prev) and the tripping minute's average (onset);
# reconnection happens at the clearance level -> use the clearance median as R_trip
R_TRIP = round(out["trip_3501_1min"]["riso_clear_minute_median"], 2)
out["trip_from_state"] = {int(k): int(v) for k, v in transitions(l1, 3501, pd.Timedelta("1min"))[0].index.map(
    lambda i: l1.sort_values("t").reset_index(drop=True).ErrNo.shift(1).iloc[i]).value_counts().items()}
R_WARN = out["warning_3601_5min"]["riso_onset_median"]
R_CLEAR = out["warning_3601_5min"]["riso_clear_median"]
out["R_trip_kohm"] = R_TRIP; out["R_warn_kohm"] = R_WARN; out["R_warn_clear_kohm"] = R_CLEAR
out["share_time_warning_by_year"] = {int(k): float(v) for k, v in d.groupby(d.t.dt.year).ErrNo.apply(lambda s: (s == 3601).mean()).items()}
out["share_time_trip_by_year"] = {int(k): float(v) for k, v in d.groupby(d.t.dt.year).ErrNo.apply(lambda s: (s == 3501).mean()).items()}
save_json(out, "thresholds.json")
print({k: v for k, v in out.items() if k != "prob_curve"})

# ---- energy accounting (2021-2024)
G5 = load_G5()
x = d.set_index("t").join(G5, how="inner").reset_index()
x = x[(x.t >= "2020-12-17")]
x["day"] = x.t.dt.normalize(); x["h"] = x.t.dt.hour + x.t.dt.minute / 60
mid = x[(x.h >= 10) & (x.h < 14) & (x.G > 600) & (x.Pac > 1)].copy()
mid["k"] = mid.Pac / (mid.G / 1000)
kd = mid.groupby("day").k.agg(lambda s: s.quantile(0.95) if len(s) >= 6 else np.nan)
kd_s = kd.rolling(15, center=True, min_periods=3).median()
x = x.merge(kd.rename("k_d"), left_on="day", right_index=True, how="left").merge(kd_s.rename("k_s"), left_on="day", right_index=True, how="left")
x["k_use"] = x.k_d.fillna(x.k_s)
x["Pexp"] = (x.k_use * x.G.clip(lower=0) / 1000)
x["short"] = (x.Pexp - x.Pac).clip(lower=0) * 5 / 60  # kWh
day = x[x.G > 20]
# morning gate: before first connection of the day
first_on = x[x.Pac > 1].groupby("day").t.min().rename("t_on")
day = day.merge(first_on, left_on="day", right_index=True, how="left")
morn_min_riso = x[(x.h >= 4) & (x.h < 10)].groupby("day").Riso.min().rename("riso_morn_min")
day = day.merge(morn_min_riso, left_on="day", right_index=True, how="left")
pre = day.t < day.t_on
cls = np.where(day.ErrNo == 3501, "trip",
      np.where(pre & (day.riso_morn_min < 1.5 * R_TRIP) & (day.ErrNo.isin([0, 3601])), "gate",
      np.where((day.ErrNo > 0) & ~day.ErrNo.isin([3601, 3501]) & (day.Pac < 1), "other_err",
      np.where(pre, "pre_start_dry", "operating"))))
day = day.assign(cls=cls)
# start-up delay vs a dry reference: on days whose morning min Riso > R_WARN (no moisture issue),
# the inverter connects at the G level g_on_ref; delay = t_on - time when G first exceeds g_on_ref
g_at_on = day[day.t == day.t_on].set_index("day").G
dry_days = morn_min_riso[morn_min_riso > R_WARN].index
g_on_ref = float(g_at_on.reindex(dry_days).median())
t_ref = day[day.G >= g_on_ref].groupby("day").t.min().rename("t_ref")
dt = (first_on - t_ref).dt.total_seconds() / 60
dtab = pd.DataFrame({"t_on": first_on, "t_ref": t_ref, "delay_min": dt}).join(morn_min_riso).join(kd.rename("k_d"))
E_day = x.groupby("day").Pac.sum() * 5 / 60; Eexp_day = x[x.G > 20].groupby("day").Pexp.sum() * 5 / 60
dtab = dtab.join(E_day.rename("E_kWh")).join(Eexp_day.rename("Eexp_kWh"))
lost = day.groupby(["day", "cls"]).short.sum().unstack(fill_value=0)
dtab = dtab.join(lost)
dtab["trip_any"] = x.groupby("day").ErrNo.apply(lambda s: bool((s == 3501).any()))
dtab["kWp"] = x.groupby("day").kWp_log.first()
dtab.index.name = "day"; dtab.to_csv(os.path.join(W, "day_table.csv"))
tot = day.groupby("cls").short.sum()
Eact = float(x.Pac.sum() * 5 / 60)
yr = day.groupby([day.t.dt.year, "cls"]).short.sum().unstack(fill_value=0)
yrE = x.groupby(x.t.dt.year).Pac.sum() * 5 / 60
el = dict(g_on_ref_Wm2=g_on_ref, n_days=int(x.day.nunique()), E_actual_MWh=Eact / 1000,
          lost_MWh={k: float(v) / 1000 for k, v in tot.items() if k != "operating"},
          lost_pct_of_actual={k: 100 * float(v) / Eact for k, v in tot.items()},
          by_year_lost_kWh=yr.round(1).to_dict(), by_year_E_kWh=yrE.round(0).to_dict(),
          delay_min_median_dry=float(dtab[dtab.riso_morn_min > R_WARN].delay_min.median()),
          delay_min_median_wet=float(dtab[dtab.riso_morn_min < 1.5 * R_TRIP].delay_min.median()),
          delay_min_q90_wet=float(dtab[dtab.riso_morn_min < 1.5 * R_TRIP].delay_min.quantile(.9)),
          n_days_gate=int((dtab.riso_morn_min < 1.5 * R_TRIP).sum()), n_days_trip=int(dtab.trip_any.sum()),
          k_d_coverage=float(x.k_d.notna().mean()))
for b in [(0, 1.5 * R_TRIP), (1.5 * R_TRIP, 5), (5, 20), (20, R_WARN), (R_WARN, 1e5)]:
    s = dtab[(dtab.riso_morn_min > b[0]) & (dtab.riso_morn_min <= b[1])]
    el.setdefault("delay_by_morning_riso", []).append(dict(lo=b[0], hi=b[1], n=len(s), delay_med=float(s.delay_min.median()), delay_q90=float(s.delay_min.quantile(.9))))
save_json(el, "energy_loss.json")
print(el)
