"""s20b - When does dividing the array into smaller monitored blocks reduce or increase the insulation-gated loss? (fifteenth review)

(B) Ranking-reversal regime map, conductance-conserving model (Eq. 4) with nominal parameters (b2 baseline, G0 as estimated, beta_ext = 1,
    whole 2021-2024 record): Delta L = L_string - L_central for string blocks of 1-20 units (6-120 kWp), string trip resistance 36.7, 50 and
    100 kOhm, start-up test or continuous monitoring, restart delay 1 or 6 records (5 or 30 min), and leakage concentration (uniform,
    Dirichlet alpha = 10, 1, 0.1 with 15 weight draws each, single array). The central inverter is the as-built 702 kWp block (R = 1.16 kOhm,
    no delay); its loss does not depend on the weights. The tolerance tau_b = (1000/R_b - G0_b)/P_b of each block is reported with the result.
    In addition, the probability of a reversal (string loss below central) in the 10,000-draw conserving Monte Carlo is related to the
    tolerance ratio tau_string / tau_central and to alpha (binned shares and a logistic fit).
(D) Separate spatial allocation of dry and moisture-activated leakage: G_b(t) = G0_b + w_d,b G_d(t) + w_w,b G_w(t), sum_b w_d,b = sum_b w_w,b = 1,
    so the conductance is still conserved. G_d(t) = min(G_tot(t), D(day)), with D(day) the 20th percentile over a centred 31-day window of the
    daily median afternoon (13-17 h, I > 300 W/m2) full-plant conductance; G_w = G_tot - G_d. Cases: same weights (uniform; concentrated),
    dry concentrated / wet diffuse, wet concentrated / dry diffuse, both concentrated at different places (independent draws), dry in one
    array / wet diffuse; concentration alpha = 1 and 0.1; 30 draws per case. The case definitions bound the possibilities; the actual
    string-level location of either component is not known.
Outputs: results/regime.json, work/regime_map.csv
"""
import numpy as np, pandas as pd, time
import statsmodels.api as sm
from avail_core import *
from cons_core import *
from sim_kernels import sys_num2_core

t0 = time.time(); OUT = {}
rg = np.random.default_rng(2011)
L_c = ca_loss("central_702", np.ones(NU), 0)
TAU_C = (1000.0 / R_T - G0) / KWP_FULL
print("central", L_c, TAU_C)

# ------------------------------------------------------------------ (B) regime map
SIZES = [1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 20]
RS = [R_TL, 50.0, 100.0]
WSETS = [("uniform", [np.ones(NU)])] + [(f"alpha={a:g}", [weights("dirichlet", a, rg) for _ in range(15)]) for a in (10.0, 1.0, 0.1)] + \
        [("single_array", [weights("single_array")] * 5)]
rows = []
for conc, ws in WSETS:
    for wi, w in enumerate(ws):
        for k in SIZES:
            o = int(rg.integers(0, k))
            for R_ in RS:
                for mode in (1, 0):
                    for d in (1, 6):
                        Ls = sys_loss(CTX, w, k, o, R_, mode, d, 0.0)
                        rows.append(dict(conc=conc, draw=wi, units=k, P_kWp=k * UNIT, R_kohm=R_, mode="start-up" if mode else "continuous", delay_steps=d,
                                         tau_b=1000.0 / (R_ * k * UNIT), L_string=Ls, L_central=L_c, dL=Ls - L_c))
    print("B", conc, round(time.time() - t0), flush=True)
rm = pd.DataFrame(rows); rm.to_csv(os.path.join(W, "regime_map.csv"), index=False)
rm.to_csv(os.path.join(R, "regime_map.csv"), index=False)          # simulated losses per case (no plant time series); shipped with results/
g = rm.groupby(["conc", "mode", "delay_steps", "R_kohm", "units"]).agg(P_kWp=("P_kWp", "first"), tau_b=("tau_b", "first"),
                                                                      dL_med=("dL", "median"), dL_q05=("dL", lambda v: v.quantile(.05)),
                                                                      dL_q95=("dL", lambda v: v.quantile(.95)), share_string_better=("dL", lambda v: float((v < 0).mean()))).reset_index()
bnd = []
for (conc, mode, d, R_), gg in g.groupby(["conc", "mode", "delay_steps", "R_kohm"]):
    gg = gg.sort_values("units"); better = gg[gg.dL_med < 0]
    bnd.append(dict(conc=conc, mode=mode, delay_steps=int(d), R_kohm=float(R_),
                    largest_block_string_better_kWp=float(better.P_kWp.max()) if len(better) else 0.0,
                    tau_ratio_at_boundary=float(better.tau_b.min() / TAU_C) if len(better) else None,
                    contiguous=bool(len(better) == 0 or (gg.dL_med.values[:len(better)] < 0).all())))
bnd = pd.DataFrame(bnd)
OUT["regime_map"] = dict(central_loss_pct=L_c, tau_central=TAU_C, sizes_kWp=[k * UNIT for k in SIZES], R_string_kohm=RS,
                         table=g.to_dict("records"), boundary=bnd.to_dict("records"))
print(bnd.to_string())

# reversal probability in the conserving Monte Carlo (10,000 draws, s13)
mcc = pd.read_csv(os.path.join(W, "mc_cons_draws.csv"))
mcc["tau_c"] = (1000.0 / mcc.R_central - mcc.G0) / KWP_FULL
rev = {}
for s_, pac in [("string_100", 100), ("string_50", 50), ("string_25", 25)]:
    # sixteenth review: the tolerance uses the block actually simulated in s13, kk = max(1, round(P_AC * ILR / 6)) whole strings of 6 kWp,
    # not the nominal P_AC * ILR
    kk = np.maximum(1, np.round(pac * mcc.ILR / UNIT)).astype(int)
    tau_s = (1000.0 / mcc.R_string - mcc.G0_string) / (UNIT * kk); ratio = tau_s / mcc.tau_c; y = (mcc[s_] < mcc.central_702).astype(int)
    ratio_nominal = (1000.0 / mcc.R_string - mcc.G0_string) / (pac * mcc.ILR) / mcc.tau_c
    X = sm.add_constant(pd.DataFrame(dict(log_ratio=np.log(ratio), log_alpha=np.log(mcc.alpha), d_string=mcc.d_string)))
    try:
        lm = sm.Logit(y, X).fit(disp=0); b = lm.params
        r50 = float(np.exp(-(b["const"] + b["log_alpha"] * np.log(1.0) + b["d_string"] * 0.5) / b["log_ratio"]))
        fit = dict(params={k: float(v) for k, v in b.items()}, ratio_50pct_at_alpha1=r50)
    except Exception as ex_:
        fit = dict(error=str(ex_))
    bins = pd.cut(ratio, [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 100]); ab = pd.cut(mcc.alpha, [0.09, 1, 10, 100.01])
    tab = y.groupby([bins, ab], observed=True).agg(["mean", "size"]).reset_index()
    tab.columns = ["tau_ratio_bin", "alpha_bin", "P_reversal", "n"]; tab = tab.astype({"tau_ratio_bin": str, "alpha_bin": str})
    rev[s_] = dict(P_reversal=float(y.mean()), tau_ratio_median=float(ratio.median()), tau_ratio_q05_q95=[float(ratio.quantile(.05)), float(ratio.quantile(.95))],
                   by_ratio_and_alpha=tab.to_dict("records"), logit=fit,
                   P_reversal_by_ratio={str(k): float(v) for k, v in y.groupby(bins, observed=True).mean().items()},
                   n_by_ratio={str(k): int(v) for k, v in y.groupby(bins, observed=True).size().items()},
                   P_reversal_by_ratio_wilson={str(k): wilson(int(v.sum()), int(len(v))) for k, v in y.groupby(bins, observed=True)},
                   block_kWp_simulated=sorted(set(float(v) for v in UNIT * kk)),
                   max_abs_ratio_change_vs_nominal_P=float((ratio / ratio_nominal - 1).abs().max()))
OUT["mc_reversal"] = rev
print({k: (round(v["P_reversal"], 4), round(v["tau_ratio_median"], 3), v["logit"].get("ratio_50pct_at_alpha1")) for k, v in rev.items()})

# ------------------------------------------------------------------ (D) dry and moisture-activated parts with separate weights
def split(mask=None):
    m = np.ones(len(x), bool) if mask is None else mask
    GA = np.maximum(GLEAK - G0, 0.0) * (KWP_FULL / KWP)
    aft = pd.Series(GA)[((x.hh >= 13) & (x.hh < 17) & (x.I > 300)).values].groupby(x.day.values[((x.hh >= 13) & (x.hh < 17) & (x.I > 300)).values]).median()
    aft = aft.reindex(pd.date_range(x.day.min(), x.day.max()))
    D = aft.rolling(31, center=True, min_periods=5).quantile(0.2).ffill().bfill()
    Dd = x.day.map(D).values
    GD = np.minimum(GA, Dd); GW = GA - GD
    return GD[m], GW[m], GA[m]
def sys_loss2(ctx, GD, GW, wd, ww, k, o, R_, mode, d, G0b):
    p = ctx["PB"][MAIN]; Wd, Cm = block_maps(wd, k, o); Ww, _ = block_maps(ww, k, o)
    num = sys_num2_core(GD, GW, ctx["LI"], Wd, Ww, Cm, float(G0b), 1000.0 / R_, 1000.0 / (R_ * HYST), int(mode), int(d), ctx["DAY"], p,
                        np.ones(len(p)), ctx["EL"], *opts())
    return float(100 * num / np.sum(p * ctx["KWP"]))
m24 = YR == 2024; CTX24 = make_ctx(m24)
GD, GW, GA = split(); GD24, GW24, _ = split(m24)
pp = PB[MAIN]
sh = dict(dry_share_of_conductance_energy_weighted=float(np.sum(pp * GD) / np.sum(pp * GA)),
          dry_share_when_central_would_trip=float(np.sum((pp * GD)[GA / KWP_FULL > TAU_C]) / max(np.sum((pp * GA)[GA / KWP_FULL > TAU_C]), 1e-12)),
          dry_share_dry_season=float(np.sum((pp * GD)[~np.isin(x.t.dt.month.values, [5, 6, 7, 8, 9, 10])]) / np.sum((pp * GA)[~np.isin(x.t.dt.month.values, [5, 6, 7, 8, 9, 10])])),
          D_median_uS=float(np.median(GD[GD > 0])) if (GD > 0).any() else 0.0)
# check: identical weights reproduce the one-component conserving model
wchk = weights("dirichlet", 0.1, rg)
chk = dict(two_component=sys_loss2(CTX, GD, GW, wchk, wchk, 20, 3, R_TL, 1, 1, 0.0), one_component=sys_loss(CTX, wchk, 20, 3, R_TL, 1, 1, 0.0))
ARC = {"central_702": (117, R_T, 0, 0, G0, True), "central_per_array": (13, R_T, 0, 0, G0, True), "string_100": (20, R_TL, 1, 1, 0.0, False),
       "string_50": (10, R_TL, 1, 1, 0.0, False), "string_25": (5, R_TL, 1, 1, 0.0, False)}
SIZ = {"TL_startup_6kWp_2024": (1, R_TL, 1, 1, 0.0), "TL_startup_12kWp_2024": (2, R_TL, 1, 1, 0.0), "lowR_cont_474kWp_2024": (79, R_T, 0, 0, G0)}
def wdraw(kind, a):
    return weights("single_array") if kind == "single" else (np.ones(NU) if kind == "uniform" else weights("dirichlet", a, rg))
CASES = {"same_uniform": ("uniform", "same"), "same_concentrated": ("conc", "same"), "dry_conc_wet_uniform": ("conc", "uniform"),
         "wet_conc_dry_uniform": ("uniform", "conc"), "both_conc_different": ("conc", "conc"), "dry_single_array_wet_uniform": ("single", "uniform")}
res = {}; rws = []
for a in (1.0, 0.1):
    for cn, (kd_, kw_) in CASES.items():
        if cn == "same_uniform" and a != 1.0: continue
        nd = 1 if cn == "same_uniform" else 30
        vals = {k: [] for k in list(ARC) + list(SIZ)}
        for i in range(nd):
            wd = wdraw("uniform" if kd_ == "uniform" else ("single" if kd_ == "single" else "conc"), a)
            ww = wd if kw_ == "same" else wdraw("uniform" if kw_ == "uniform" else "conc", a)
            for k_, (kk, R_, mode, d, G0b, al) in ARC.items():
                vals[k_].append(sys_loss2(CTX, GD, GW, wd, ww, kk, 0 if al else int(rg.integers(0, kk)), R_, mode, d, G0b))
            for k_, (kk, R_, mode, d, G0b) in SIZ.items():
                vals[k_].append(sys_loss2(CTX24, GD24, GW24, wd, ww, kk, int(rg.integers(0, kk)), R_, mode, d, G0b))
        lab = cn if cn == "same_uniform" else f"{cn}|alpha={a:g}"
        res[lab] = {k: dict(median=float(np.median(v)), q05=float(np.quantile(v, .05)), q95=float(np.quantile(v, .95)),
                            share_le_1pct=float(np.mean(np.array(v) <= 1.0))) for k, v in vals.items()}
        res[lab]["P_string100_gt_central"] = float(np.mean(np.array(vals["string_100"]) > np.array(vals["central_702"])))
        res[lab]["P_string25_gt_central"] = float(np.mean(np.array(vals["string_25"]) > np.array(vals["central_702"])))
        res[lab]["P_perarray_lt_central"] = float(np.mean(np.array(vals["central_per_array"]) < np.array(vals["central_702"])))
        print("D", lab, round(time.time() - t0), {k: round(v["median"], 2) for k, v in res[lab].items() if isinstance(v, dict)}, flush=True)
OUT["dry_wet_allocation"] = dict(split=sh, check_identical_weights=chk, n_draws=30, cases=res,
                                 definition="G_d = min(G_tot, D(day)), D = 20th percentile over a centred 31-day window of daily median afternoon (13-17 h, I > 300) conductance; G_w = G_tot - G_d")
save_json(OUT, "regime.json")
