"""s19 - Robustness of the event-attributed loss (tenth internal review, items 6 and 7; no new data).

(A) Dew-gated start classification: the event-attributed loss counts the pre-connection shortfall on mornings whose minimum R_iso (04-10 h) was
    below m x 1.30 kOhm (the clearance resistance), m = 1.5 in the main analysis. This is an empirical classification heuristic, not a
    manufacturer-specified threshold; m is varied over 1.0, 1.25, 1.5, 2.0 and 3.0, and the variant without any R_iso condition is given as an
    upper bound (all pre-connection shortfall with no other event).
(B) Available-power baseline fitting: b1/b2 are fitted on midday records (10-14 h, I > 600 W/m2) and b3 on records with I > 300 W/m2, all
    restricted to 'normal' records (event code 0 or 3601, P_ac > 1 kW), i.e. trips and other recorded error states are excluded, but records with
    the insulation warning (3601) active are kept. The fit is repeated (i) without warning-active records, (ii) without whole days that contain any
    trip or other non-normal event code, (iii) both, and (iv) without the top 1% of P_ac per capacity level (possible power limitation).
    Reported: change of the daily b2 coefficient, of baseline accuracy and of the event-attributed loss.
Output: results/attribution_checks.json
"""
import numpy as np, pandas as pd
from avail_core import *

E_act = float(x.Pac.sum() * 5 / 60)
out = {}

# ---------------------------------------------------------------- (A) dew-gate multiplier
def event_loss(Pb, gate_mult=1.5, no_riso=False):
    sh = (Pb - x.Pac).clip(lower=0) * 5 / 60
    trip = (x.ErrNo == 3501) & (x.I > 20)
    cond = pd.Series(True, index=x.index) if no_riso else (x.rmorn < gate_mult * R_GATE)
    gate = pre & cond & x.ErrNo.isin([0, 3601]) & (x.I > 20) & ~trip
    return dict(trip_kWh=float(sh[trip].sum()), gate_kWh=float(sh[gate].sum()), total_kWh=float(sh[trip | gate].sum()),
                pct_of_actual=float(100 * sh[trip | gate].sum() / E_act), n_gate_days=int(x.day[gate].nunique()))
A = {}
for b in BASE:
    for m in (1.0, 1.25, 1.5, 2.0, 3.0):
        A[f"{b}|m={m}"] = event_loss(x["P_" + b], m)
    A[f"{b}|no_riso_condition"] = event_loss(x["P_" + b], no_riso=True)
main_ref = A[f"{MAIN}|m=1.5"]
out["dew_gate_multiplier"] = dict(R_clear_kohm=R_GATE, results=A,
                                  reproduces_main=bool(abs(main_ref["total_kWh"] - load_json("availability.json")["event_attributed_loss"][MAIN]["total_kWh"]) < 1e-6))

# ---------------------------------------------------------------- (B) baseline refits
nonnormal_day = x.groupby("day").ErrNo.transform(lambda s: (~s.isin([0, 3601])).any())
top1 = x.Pac > x.groupby("kWp_log").Pac.transform(lambda s: s.quantile(0.99))
base_normal = x.ErrNo.isin([0, 3601]) & (x.Pac > 1)
VARIANTS = {"as_published": base_normal,
            "no_warning_records": base_normal & (x.ErrNo == 0),
            "no_days_with_events": base_normal & ~nonnormal_day,
            "no_warning_no_event_days": base_normal & (x.ErrNo == 0) & ~nonnormal_day,
            "no_top1pct_power": base_normal & ~top1}
def fit_b2(normal_fit):
    mid = x[normal_fit & (x.hh >= 10) & (x.hh < 14) & (x.I > 600)].copy(); mid["k"] = mid.Pac / (mid.I / 1000)
    kd = mid.groupby("day").k.agg(lambda s: s.quantile(0.50) if len(s) >= 6 else np.nan)
    ks = kd.reindex(pd.date_range(kd.index.min(), kd.index.max())).rolling(15, center=True, min_periods=3).median()
    k = x.day.map(kd).fillna(x.day.map(ks))
    return k * x.I.clip(lower=0) / 1000, kd
eval_normal = x.ErrNo.isin([0, 3601]) & (x.Pac > 1) & (x.I > 50)
B = {}; ref_P = None
for v, msk in VARIANTS.items():
    P, kd = fit_b2(msk)
    if v == "as_published": ref_P = P; ref_kd = kd
    ok = P.notna()
    err = (P - x.Pac)[eval_normal & ok]
    common = kd.dropna().index.intersection(ref_kd.dropna().index)
    # strict comparison: only days on which this variant fitted its own coefficient (no fallback to the published baseline)
    own = x.day.isin(kd.dropna().index) & x.day.isin(ref_kd.dropna().index)
    sh_v = (P - x.Pac).clip(lower=0) * 5 / 60; sh_r = (ref_P - x.Pac).clip(lower=0) * 5 / 60
    trip_ = (x.ErrNo == 3501) & (x.I > 20); gate_ = pre & (x.rmorn < 1.5 * R_GATE) & x.ErrNo.isin([0, 3601]) & (x.I > 20) & ~trip_
    ev_ = (trip_ | gate_) & own; E_own = float(x.Pac[own].sum() * 5 / 60)
    common_days = dict(n_days=int(x.day[own].nunique()), share_of_event_loss_main=float(sh_r[(trip_ | gate_) & own].sum() / sh_r[trip_ | gate_].sum()),
                       loss_pct_variant=float(100 * sh_v[ev_].sum() / E_own), loss_pct_main=float(100 * sh_r[ev_].sum() / E_own))
    B[v] = dict(common_days=common_days, n_fit_records=int((msk & (x.hh >= 10) & (x.hh < 14) & (x.I > 600)).sum()), n_days_with_k=int(kd.notna().sum()),
                k_median=float(kd.median()), k_change_median_pct=float(100 * np.median(kd[common] / ref_kd[common] - 1)),
                nRMSE_pct=float(100 * np.sqrt((err ** 2).mean()) / x.Pac[eval_normal & ok].mean()),
                MBE_pct=float(100 * err.mean() / x.Pac[eval_normal & ok].mean()),
                share_records_without_baseline=float(1 - ok.mean()),
                share_event_loss_on_fallback_records=float(sh_r[(trip_ | gate_) & ~ok].sum() / sh_r[trip_ | gate_].sum()),
                share_event_loss_on_own_fit_days=float(sh_r[(trip_ | gate_) & x.day.isin(kd.dropna().index)].sum() / sh_r[trip_ | gate_].sum()),
                # exact three-way partition of the main event loss for this variant: own daily fit / running median of refits / published fallback
                share_event_loss_on_running_median=float(sh_r[(trip_ | gate_) & ok & ~x.day.isin(kd.dropna().index)].sum() / sh_r[trip_ | gate_].sum()),
                event_loss=event_loss(P.fillna(ref_P)))
B["as_published"]["reproduces_P_b2"] = float(np.nanmax(np.abs(ref_P - x["P_b2"])))
out["baseline_refit"] = dict(fit_rule="b2: daily median of P_ac/(I/1000) over 10-14 h records with I > 600 W/m2 and >= 6 records; "
                                      "15-day centred running median for days without a fit; fitting records restricted to the variant's mask",
                             results=B)
save_json(out, "attribution_checks.json")
print("A", {k: round(v["pct_of_actual"], 3) for k, v in A.items() if k.startswith(MAIN)}, "reproduces", out["dew_gate_multiplier"]["reproduces_main"])
print("B", {k: (round(v["k_change_median_pct"], 2), round(v["event_loss"]["pct_of_actual"], 3), round(v["MBE_pct"], 2)) for k, v in B.items()},
      "repro", B["as_published"]["reproduces_P_b2"])
