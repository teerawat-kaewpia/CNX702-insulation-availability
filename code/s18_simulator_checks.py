"""s18 - Simulator checks requested by the seventh internal review (code inspection by the reviewer).

(A) Timestamp-gap audit of the simulation record (5-min records, 17 Dec 2020 - 2024): gaps between consecutive records, the available energy
    after gaps, and gaps that fall while the simulated central inverter is offline.
(B) Overnight behaviour: the records cover 24 h, so the day boundary of the simulator (midnight) falls in darkness, where available power is
    zero. Empirical evidence from the records: insulation resistance at the first grid connection of the day and at reconnections after a trip,
    relative to the trip (1.16 kOhm) and clearance (1.30 kOhm) values.
(C) Paired sensitivity of the conserving Monte Carlo to the protection-logic assumptions (sim_kernels.SIMOPT): every draw is evaluated
    under all variants with the same parameters, allocation and month weights (seeds (1818, i)):
      V0 original (state cleared at midnight; one-shot start-up test; delays in records; gaps ignored)
      V1 continuous-monitor state and delay carried over midnight
      V2 start-up qualification must hold during the restart delay
      V3 delays counted in elapsed time (gaps shorten them)
      V4 state cleared after gaps of >= 30 min (re-qualification after a gap)
      V5 V1 + V2 + V3 (most restrictive combination)
(D) The same variants for the uncertainty-aware sizing at the reported boundary sizes, with the 10,000 fine-grid draws of s16 (seeds (1303, 99, i)).
Output: results/simulator_checks.json
"""
import os, time
import numpy as np, pandas as pd
from avail_core import *
from cons_core import *
import sim_kernels

OUT = {}
VAR = {"V0_original": dict(cont_reset=True, requal=False, timebased=False, gap_reset=0),
       "V1_carry_over_midnight": dict(cont_reset=False, requal=False, timebased=False, gap_reset=0),
       "V2_requalify_during_delay": dict(cont_reset=True, requal=True, timebased=False, gap_reset=0),
       "V3_time_based_delay": dict(cont_reset=True, requal=False, timebased=True, gap_reset=0),
       "V4_reset_after_30min_gap": dict(cont_reset=True, requal=False, timebased=False, gap_reset=6),
       "V5_V1+V2+V3": dict(cont_reset=False, requal=True, timebased=True, gap_reset=0)}
def use(v): sim_kernels.SIMOPT.update(VAR[v])

# ------------------------------------------------------------------ (A) gap audit
p_main = PB[MAIN] * KWP
same = np.r_[False, DAY[1:] == DAY[:-1]]
g_in = EL[same]
off_cb = sim(GLEAK, 1000.0 / R_T, 1000.0 / R_C, 0, 0, DAY, PB[MAIN])
after_gap = same & (EL > 1)
OUT["gaps"] = dict(n_records=int(len(EL)), n_days=int(len(np.unique(DAY))),
                   within_day_gaps_gt5min=int((g_in > 1).sum()), share_of_intervals=float((g_in > 1).mean()),
                   gaps_ge30min=int((g_in >= 6).sum()), gaps_ge60min=int((g_in >= 12).sum()),
                   missing_steps_within_days=int((g_in - 1).sum()),
                   missing_time_share=float((g_in - 1).sum() / g_in.sum()),
                   daylight_gaps=int((after_gap & (PB[MAIN] > 0)).sum()),
                   gaps_while_central_offline=int((after_gap & np.r_[False, off_cb[:-1]]).sum()),
                   energy_share_of_records_after_gap=float(p_main[after_gap].sum() / p_main.sum()),
                   gap_minutes_distribution={str(int(k * 5)): int(v) for k, v in pd.Series(g_in[g_in > 1]).value_counts().sort_index().head(12).items()})
print("A", OUT["gaps"])

# ------------------------------------------------------------------ (B) overnight behaviour, empirical
x_ = x[["t", "day", "Pac", "Riso", "ErrNo"]].copy()
fc = x_[x_.Pac > 1].groupby("day").head(1)
rec = []
for _, gg in x_.groupby("day"):
    tr = (gg.ErrNo == 3501).values; pac = gg.Pac.values; ri = gg.Riso.values; seen = False
    for j in range(len(gg)):
        if tr[j]: seen = True
        elif seen and pac[j] > 1: rec.append(ri[j]); seen = False
rec = np.array(rec)
hh = x.hh.values
last = x_.groupby("day").tail(1)
# simulated central (as-built) state at midnight when carried over: share of nights with the trip state still set at 00:00
use("V1_carry_over_midnight"); off_c1 = sim(GLEAK, 1000.0 / R_T, 1000.0 / R_C, 0, 0, DAY, PB[MAIN]); use("V0_original")
first_of_day = np.r_[True, DAY[1:] != DAY[:-1]]
OUT["overnight"] = dict(
    records_cover_24h=True, median_first_record_h=float(x.groupby("day").hh.min().median()), median_last_record_h=float(x.groupby("day").hh.max().median()),
    days_first_record_at_midnight=int(np.sum(first_of_day & (hh == 0))),
    available_power_at_00h_records_max=float(PB[MAIN][first_of_day & (hh == 0)].max()),
    days_first_record_in_daylight=int(np.sum(first_of_day & (PB[MAIN] > 0))),
    days_ending_in_trip_event=int((last.ErrNo == 3501).sum()),
    first_connection_n=int(len(fc)), first_connection_riso_in_band=int(fc.Riso.between(R_T, R_C - 1e-9).sum()),
    first_connection_riso_below_trip=int((fc.Riso < R_T).sum()),
    first_connection_riso_q05_q50=[float(fc.Riso.quantile(0.05)), float(fc.Riso.median())],
    reconnection_after_trip_n=int(len(rec)), reconnection_riso_in_band=int(((rec >= R_T) & (rec < R_C)).sum()),
    reconnection_riso_q05_q50=[float(np.quantile(rec, 0.05)), float(np.median(rec))],
    sim_central_tripped_at_midnight_if_carried=int(np.sum(off_c1[first_of_day])),
    sim_central_offline_records_differ_V1_vs_V0=int(np.sum(off_c1 != off_cb)),
    sim_central_offline_daylight_records_differ=int(np.sum((off_c1 != off_cb) & (PB[MAIN] > 0))),
    note="5-min snapshots of R_iso; the clearance value 1.30 kOhm is the median at the clearing minute in 1-min data, so a 5-min value at "
         "reconnection inside the band does not by itself show that the band is ignored")
print("B", OUT["overnight"])

# ------------------------------------------------------------------ (C) paired Monte Carlo over the protection-logic variants
UMM = (UM - 1) % 12
STRAT = {m: np.where(UMM == m)[0] for m in range(12)}
def month_weights(rg):                       # identical to s13
    wm = np.zeros(len(UM))
    for m, ii in STRAT.items():
        if len(ii): wm += np.bincount(rg.choice(ii, len(ii)), minlength=len(UM))
    return wm
def draw_params(rg, vmax=None):              # identical to s13
    vm = float(rg.choice([1000.0, 1100.0])) if vmax is None else float(vmax)
    return dict(beta=rg.uniform(0.0, 1.5), G0=rg.uniform(0, G0), G0_string=rg.uniform(0, G0), R_central=rg.uniform(1.16, 1.48), V_max=vm,
                R_string=float(np.exp(rg.uniform(np.log(vm / 30), np.log(100.0)))), ILR=rg.uniform(1.1, 1.4),
                d_central=int(rg.integers(0, 2)), d_string=int(rg.integers(0, 2)), baseline=BASE[rg.integers(0, 3)])
MCK = ["central_702", "central_per_array", "string_100", "string_50", "string_25", "string_100_cont"]
NMC = int(os.environ.get("CNX702_S18_N", "10000"))
rows = []; t0 = time.time()
for i in range(NMC):
    rg = np.random.default_rng([1818, i])
    pr = draw_params(rg); al = float(np.exp(rg.uniform(np.log(0.1), np.log(100.0)))); be = float(rg.uniform(0.5, 1.5))
    wmon = month_weights(rg); w = weights("dirichlet", al, rg); ctx = make_ctx(bext=be)
    offs = {}
    for k in MCK:
        if k.startswith("string"):
            kk = max(1, int(round({"string_100": 100, "string_50": 50, "string_25": 25, "string_100_cont": 100}[k] * pr["ILR"] / UNIT)))
            offs[k] = (kk, int(rg.integers(0, kk)))
        else:
            offs[k] = (CA[k]["k"], int(rg.integers(0, CA[k]["k"])))
    for v in VAR:
        use(v); row = dict(draw=i, variant=v, alpha=al, beta_ext=be, d_string=pr["d_string"], d_central=pr["d_central"])
        for k in MCK:
            kk, o = offs[k]
            if k.startswith("string"):
                row[k] = ca_loss(k, w, o, ctx=ctx, k=kk, R=pr["R_string"], d=pr["d_string"], G0b=pr["G0_string"], G0s=pr["G0"], base=pr["baseline"], wmon=wmon)
            else:
                row[k] = ca_loss(k, w, o, ctx=ctx, R=pr["R_central"], d=pr["d_central"], G0s=pr["G0"], base=pr["baseline"], wmon=wmon)
        rows.append(row)
    if i % 500 == 0: print("mc", i, round(time.time() - t0), flush=True)
use("V0_original")
mc = pd.DataFrame(rows); mc.to_csv(os.path.join(W, "s18_paired_mc.csv"), index=False)
base = mc[mc.variant == "V0_original"].set_index("draw")
res = {}
for v, g in mc.groupby("variant"):
    g = g.set_index("draw")
    res[v] = {k: dict(q05=float(g[k].quantile(0.05)), q50=float(g[k].median()), q95=float(g[k].quantile(0.95)),
                      paired_diff_median=float((g[k] - base[k]).median()), paired_diff_q95=float((g[k] - base[k]).quantile(0.95)),
                      paired_diff_max=float((g[k] - base[k]).max()), share_changed=float(((g[k] - base[k]).abs() > 1e-9).mean())) for k in MCK}
    res[v]["ratio_of_medians_string100_central"] = float(g.string_100.median() / g.central_702.median())
    res[v]["P_string100_gt_central702"] = float((g.string_100 > g.central_702).mean())
OUT["paired_mc"] = dict(n=NMC, seeds="(1818, i)", variants=VAR, results=res)
print("C", {v: {k: round(r[k]["q50"], 3) for k in MCK} for v, r in res.items()})

# ------------------------------------------------------------------ (D) sizing at the boundary sizes, same draws as s16
m24 = YR == 2024
GRID = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80, 95, 117]
FINE_LR = list(range(60, 97)); FINE_TL = [1, 2, 3]; EXTRA = [k for k in FINE_LR + FINE_TL if k not in GRID]
DES2 = {"low_R_continuous": dict(R="Rc", mode=0, d="dc", G0b="G0"), "TL_startup": dict(R="Rs", mode=1, d="ds", G0b="G0s"),
        "TL_continuous": dict(R="Rs", mode=0, d="ds", G0b="G0s")}
def size_loss(ctx, dr, des, kk, Fv):         # identical to s13/s16
    pr = dr["pr"]
    R_ = pr["R_central"] if des["R"] == "Rc" else pr["R_string"]; d_ = pr["d_central"] if des["d"] == "dc" else pr["d_string"]
    G0b = pr["G0"] if des["G0b"] == "G0" else pr["G0_string"]
    return sys_loss(ctx, dr["w"], kk, 0 if kk >= 117 else dr["off"][kk], R_, des["mode"], d_, G0b, G0s=pr["G0"], base=pr["baseline"], F=Fv, wmon=dr["wmon"])
EVAL = [("low_R_continuous", 78), ("low_R_continuous", 79), ("low_R_continuous", 80), ("TL_startup", 1), ("TL_startup", 2), ("TL_continuous", 1)]
NR = int(os.environ.get("CNX702_S18_NR", "10000"))
ok = {v: {f"{a}|{b}": 0 for a, b in EVAL} for v in VAR}; t0 = time.time()
for i in range(NR):
    rg = np.random.default_rng([1303, 99, i])
    pr = draw_params(rg, vmax=1100.0); al = float(np.exp(rg.uniform(np.log(0.1), np.log(100.0)))); pr["beta_ext"] = float(rg.uniform(0.5, 1.5))
    dr = dict(pr=pr, w=weights("dirichlet", al, rg), wmon=month_weights(rg), off={kk: int(rg.integers(0, kk)) for kk in GRID})
    dr["off"].update({kk: int(rg.integers(0, kk)) for kk in EXTRA})
    ctx = make_ctx(m24, bext=pr["beta_ext"])
    for v in VAR:
        use(v)
        for dn, kk in EVAL: ok[v][f"{dn}|{kk}"] += int(size_loss(ctx, dr, DES2[dn], kk, 1.0) <= 1.0)
    if i % 500 == 0: print("size", i, round(time.time() - t0), flush=True)
use("V0_original")
siz = {v: {k: dict(P_kWp=float(int(k.split("|")[1]) * UNIT), p_comply=c / NR, wilson95=wilson(c, NR)) for k, c in d.items()} for v, d in ok.items()}
OUT["sizing"] = dict(n=NR, seeds="(1303, 99, i), identical to s16", results=siz)
print("D", {v: {k: round(r["p_comply"], 4) for k, r in d.items()} for v, d in siz.items()})
save_json(OUT, "simulator_checks.json")
