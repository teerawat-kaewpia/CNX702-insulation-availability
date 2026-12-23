"""s13 - Analyses added for the second internal review.

(A) Energy reconciliation audit: records, days and energy after each processing filter, from the
    s04 event table (2,087 MWh) to the availability-model data set (1,585 MWh); loss denominators.
(B) Conductance-conserving allocation (S14): the full 702-kWp plant is divided into 117 units of 6 kWp; the
    array conductance extrapolated to the full plant, G_tot(t) = G_arr(t) * 702 / P_obs(t) (as for the beta-model
    architectures), is distributed with fixed weights w ~ Dirichlet(alpha) (alpha = inf: uniform; 10, 1, 0.1:
    increasingly concentrated; single-array: all leakage in one 78-kWp array). A block of k units carries
    G_b(t) = G0_b + G_tot(t) * sum_{u in b} w_u, so sum_b (G_b - G0_b) = G_tot exactly for every architecture.
    System loss L_sys = sum_b sum_t p(t) c_b (1 - A_b(t)) / sum_t p(t) 702.
(C) Monte Carlo v2: beta-model with beta ~ U(0, 1.5), 5,000 draws, convergence of quantiles; and a
    conserving-allocation Monte Carlo (alpha log-uniform 0.1-100) with 1,000 draws.
(D) Uncertainty-aware block sizing (S15, conserving model, 2024 conditions): largest block size whose
    q-quantile of system loss is <= L_max (q = 0.5, 0.9, 0.95), or "no feasible block size".
(E) Switching-model agreement on one common data set: all steps vs daylight steps, by year and capacity
    period; precision, recall, F1.
(F) Conductance floor (log of non-positive values): share of clipped values; floors 0.001/0.01/0.1 uS and
    dropping clipped values; memory model, wet-dawn and dry-afternoon trends; equivalence (TOST) of the
    dry trend with margin +-5 %/yr.
(G) Early warning: PR-AUC, Brier score, calibration slope/intercept and month-block bootstrap CIs; rolling
    (out-of-sample) selection of the evening-R_iso cut.
Outputs: results/review2.json, work/mc2_draws.csv, work/mc_cons_draws.csv, work/sizing_curve.csv
"""
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from avail_core import *

rng2 = np.random.default_rng(1303)
yrs = [2021, 2022, 2023, 2024]
rob = load_json("robustness.json"); mm = load_json("moisture_memory.json")
R2 = {}

# ------------------------------------------------------------------ (A) energy audit
d0 = attach_capacity(load_inv5())
G5 = load_G5()
a0 = d0.set_index("t").join(G5, how="inner").reset_index()
steps = []
def rec(lab, df, note):
    E = float(df.Pac.sum() * 5 / 60 / 1000)
    steps.append(dict(step=lab, note=note, n_records=int(len(df)), n_days=int(df.t.dt.normalize().nunique()), E_MWh=E,
                      E_by_year_MWh={int(y): float(v) for y, v in (df.groupby(df.t.dt.year).Pac.sum() * 5 / 60 / 1000).items()}))
rec("0", a0, "5-min inverter records joined to on-site irradiance (all years)")
a1 = a0[a0.t >= "2020-12-17"]; rec("1", a1, "from 2020-12-17 (s04 event table; denominator of the earlier 2,087 MWh)")
a2 = a1[a1.Riso.between(0.1, 1000)]; rec("2", a2, "valid R_iso reading (0.1-1000 kOhm)")
a3 = a2[a2.kWp_log > 0]; rec("3", a3, "connected capacity known from the operator log")
a4 = a3[a3.G.notna()]; rec("4", a4, "on-site irradiance available (pyranometer reading in the 5-min interval)")
rec("5", x, "all three available-power baselines defined (daily ratio or 15-day running median available)")
rm = {}
r12 = a1[~a1.Riso.between(0.1, 1000)]
rm["invalid_Riso"] = dict(n=int(len(r12)), E_MWh=float(r12.Pac.sum() * 5 / 60 / 1000), n_missing=int(r12.Riso.isna().sum()),
                          n_out_of_range=int(r12.Riso.notna().sum()), by_year_MWh={int(y): float(v) for y, v in (r12.groupby(r12.t.dt.year).Pac.sum() * 5 / 60 / 1000).items()},
                          share_of_records_with_Pac_gt_1=float((r12.Pac > 1).mean()))
r23 = a2[~(a2.kWp_log > 0)]
rm["no_capacity"] = dict(n=int(len(r23)), E_MWh=float(r23.Pac.sum() * 5 / 60 / 1000),
                         months=sorted(set(r23.t.dt.to_period("M").astype(str))))
r34 = a3[a3.G.isna()]
rm["no_irradiance"] = dict(n=int(len(r34)), E_MWh=float(r34.Pac.sum() * 5 / 60 / 1000),
                           by_year_MWh={int(y): float(v) for y, v in (r34.groupby(r34.t.dt.year).Pac.sum() * 5 / 60 / 1000).items()})
rm["no_baseline"] = dict(n=int(len(a4) - len(x)), E_MWh=float((a4.Pac.sum() - x.Pac.sum()) * 5 / 60 / 1000))
den = {}
for b in BASE:
    Eav = float(np.sum(x["P_" + b].values) * 5 / 60)
    den[b] = dict(E_available_MWh=Eav / 1000, event_loss_pct_of_actual=ev[b]["pct_of_actual"],
                  event_loss_pct_of_available=100 * ev[b]["total_kWh"] / Eav)
R2["energy_audit"] = dict(steps=steps, removed=rm, denominators=den, E_actual_model_MWh=float(x.Pac.sum() * 5 / 60 / 1000))
print("audit", [(s["step"], s["n_records"], round(s["E_MWh"], 1)) for s in steps])

# ------------------------------------------------------------------ (B) conserving allocation
from cons_core import *
import cons_core; cons_core.rng2 = rng2
CTX = make_ctx(); m24 = YR == 2024; CTX24 = make_ctx(m24)
# check: central_702 with any weights equals the as-operated plant
chk = ca_loss("central_702", np.ones(NU), 0)
cons = dict(check_central702_equals_beta1=dict(conserving=chk, beta_model=loss(arch_off(ARCH["central_702"]))))
CASES = [("uniform", None, 20), ("dirichlet", 10.0, 40), ("dirichlet", 1.0, 40), ("dirichlet", 0.1, 40), ("single_array", None, 20)]
tab = {}
for kind, al, nd in CASES:
    lab = kind if al is None else f"alpha={al:g}"
    vals = {k: [] for k in CA}
    for i in range(nd):
        w = weights(kind, al)
        for k, a in CA.items():
            o = int(rng2.integers(0, a["k"]))
            vals[k].append(ca_loss(k, w, o))
    tab[lab] = {k: dict(median=float(np.median(v)), q05=float(np.quantile(v, 0.05)), q95=float(np.quantile(v, 0.95)), n=len(v)) for k, v in vals.items()}
    print(lab, {k: round(v["median"], 2) for k, v in tab[lab].items()})
cons["by_concentration"] = tab
# beta-model check: uniform conserving vs beta = 1
cons["beta1_model"] = {k: loss(arch_off(ARCH[k])) for k in ARCH}
R2["conserving"] = cons

# ------------------------------------------------------------------ (C) Monte Carlo v2
def draw_params(rg, vmax=None):
    # string trip resistance sampled jointly with the inverter voltage class: R_b ~ log-uniform(V_max/30 mA, 100 kOhm), V_max in {1000, 1100} V
    vm = float(rg.choice([1000.0, 1100.0])) if vmax is None else float(vmax)
    return dict(beta=rg.uniform(0.0, 1.5), G0=rg.uniform(0, G0), G0_string=rg.uniform(0, G0), R_central=rg.uniform(1.16, 1.48), V_max=vm,
                R_string=float(np.exp(rg.uniform(np.log(vm / 30), np.log(100.0)))), ILR=rg.uniform(1.1, 1.4),
                d_central=int(rg.integers(0, 2)), d_string=int(rg.integers(0, 2)), baseline=BASE[rg.integers(0, 3)])
# calendar-month block bootstrap, stratified by calendar month: each month of the record is replaced by a month drawn with replacement from the
# same calendar month of other years, so the seasonal composition is preserved. The bootstrap only re-weights months of the original
# continuous series (the simulation itself is not re-ordered), so no switching state is carried across artificial month junctions.
UMM = (UM - 1) % 12
STRAT = {m: np.where(UMM == m)[0] for m in range(12)}
def month_weights(rg):
    wm = np.zeros(len(UM))
    for m, ii in STRAT.items():
        if len(ii): wm += np.bincount(rg.choice(ii, len(ii)), minlength=len(UM))
    return wm
NMC2 = 10000; rows = []
MCK = ["central_702", "central_per_array", "string_100", "string_50", "string_25"]
for i in range(NMC2):
    pr = draw_params(rng2); wmon = month_weights(rng2)
    p = PB[pr["baseline"]]; wp = p * wmon[MIDX]; row = dict(pr)
    for k in MCK:
        a = dict(ARCH[k])
        if "ILR" in a: a.update(R=pr["R_string"], ILR=pr["ILR"], G0b=pr["G0_string"], d=pr["d_string"])
        else: a.update(R=pr["R_central"], d=pr["d_central"])
        off = arch_off(a, beta=pr["beta"], G0s=pr["G0"], base=pr["baseline"])
        row[k] = float(100 * np.sum(wp * off) / np.sum(wp))
    rows.append(row)
mc2 = pd.DataFrame(rows); mc2.to_csv(os.path.join(W, "mc2_draws.csv"), index=False)
QS = ["0.05", "0.5", "0.95"]
conv = {}
for n in [250, 500, 1000, 2000, 5000, 10000]:
    s = mc2.iloc[:n]
    conv[n] = {k: {q: float(s[k].quantile(float(q))) for q in QS} for k in MCK}
    conv[n]["P_string25_gt_central"] = float((s.string_25 > s.central_702).mean())
# batch-means standard error of the quantiles (10 batches of 1,000)
bse = {k: {q: float(np.std([mc2[k].iloc[j * 1000:(j + 1) * 1000].quantile(float(q)) for j in range(10)], ddof=1) / np.sqrt(10)) for q in QS} for k in MCK}
R2["monte_carlo_v2"] = dict(n=NMC2, beta_range=[0.0, 1.5], quantiles=conv[10000], convergence=conv, batch_se=bse,
                            P_string100_gt_central702=float((mc2.string_100 > mc2.central_702).mean()),
                            P_string50_gt_central702=float((mc2.string_50 > mc2.central_702).mean()),
                            P_string25_gt_central702=float((mc2.string_25 > mc2.central_702).mean()),
                            P_perarray_lt_central702=float((mc2.central_per_array < mc2.central_702).mean()),
                            perarray_max=float(mc2.central_per_array.max()), perarray_q95=float(mc2.central_per_array.quantile(0.95)),
                            share_perarray_zero=float((mc2.central_per_array == 0).mean()),
                            perarray_by_beta={f"{lo}-{hi}": float(mc2[(mc2.beta >= lo) & (mc2.beta < hi)].central_per_array.median()) for lo, hi in [(0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 1.5)]})
print("MC2", R2["monte_carlo_v2"]["quantiles"])
# conserving Monte Carlo
import time; t0 = time.time()
# main analysis: 10,000 draws; the full-plant extrapolation exponent beta_ext ~ U(0.5, 1.5) is propagated together with the other parameters
NMCC = 10000; rows = []
for i in range(NMCC):
    pr = draw_params(rng2); al = float(np.exp(rng2.uniform(np.log(0.1), np.log(100.0)))); pr["alpha"] = al
    pr["beta_ext"] = float(rng2.uniform(0.5, 1.5)); ctx = make_ctx(bext=pr["beta_ext"])
    wmon = month_weights(rng2)
    w = weights("dirichlet", al); row = dict(pr)
    for k in MCK:
        a = CA[k]
        if k.startswith("string"):
            kk = max(1, int(round({"string_100": 100, "string_50": 50, "string_25": 25}[k] * pr["ILR"] / UNIT)))
            row[k] = ca_loss(k, w, int(rng2.integers(0, kk)), ctx=ctx, k=kk, R=pr["R_string"], d=pr["d_string"], G0b=pr["G0_string"],
                             G0s=pr["G0"], base=pr["baseline"], wmon=wmon)
        else:
            row[k] = ca_loss(k, w, int(rng2.integers(0, a["k"])), ctx=ctx, R=pr["R_central"], d=pr["d_central"], G0s=pr["G0"],
                             base=pr["baseline"], wmon=wmon)
    rows.append(row)
mcc = pd.DataFrame(rows); mcc.to_csv(os.path.join(W, "mc_cons_draws.csv"), index=False)
R2["monte_carlo_conserving"] = dict(n=NMCC, alpha_range=[0.1, 100], beta_ext_range=[0.5, 1.5], quantiles={k: {q: float(mcc[k].quantile(float(q))) for q in QS} for k in MCK},
                                    P_string100_gt_central702=float((mcc.string_100 > mcc.central_702).mean()),
                                    P_string50_gt_central702=float((mcc.string_50 > mcc.central_702).mean()),
                                    P_string25_gt_central702=float((mcc.string_25 > mcc.central_702).mean()),
                                    P_perarray_lt_central702=float((mcc.central_per_array < mcc.central_702).mean()),
                                    perarray_q95=float(mcc.central_per_array.quantile(0.95)), perarray_max=float(mcc.central_per_array.max()),
                                    perarray_by_alpha={f"{lo}-{hi}": float(mcc[(mcc.alpha >= lo) & (mcc.alpha < hi)].central_per_array.median()) for lo, hi in [(0.1, 1), (1, 10), (10, 100.01)]},
                                    batch_se={k: {q: float(np.std([mcc[k].iloc[j * 1000:(j + 1) * 1000].quantile(float(q)) for j in range(10)], ddof=1) / np.sqrt(10)) for q in QS} for k in MCK},
                                    convergence={n: {k: {q: float(mcc[k].iloc[:n].quantile(float(q))) for q in QS} for k in MCK} for n in [250, 500, 1000, 2000, 5000, 10000]},
                                    by_beta_ext={f"{lo}-{hi}": {k: float(mcc[(mcc.beta_ext >= lo) & (mcc.beta_ext < hi)][k].median()) for k in MCK} for lo, hi in [(0.5, 0.833), (0.833, 1.167), (1.167, 1.51)]},
                                    ratio_of_medians_string100_central=float(mcc.string_100.median() / mcc.central_702.median()),
                                    paired_ratio_string100_central=dict(median=float((mcc.string_100 / mcc.central_702).median()),
                                                                        q05=float((mcc.string_100 / mcc.central_702).quantile(0.05)),
                                                                        q95=float((mcc.string_100 / mcc.central_702).quantile(0.95))),
                                    by_vmax={str(int(v)): {k: float(g[k].median()) for k in MCK} for v, g in mcc.groupby("V_max")},
                                    month_bootstrap="stratified by calendar month (weights on months of the original series)")
R2["monte_carlo_v2"]["paired_ratio_string100_central"] = dict(median=float((mc2.string_100 / mc2.central_702).median()))
print("MCC", R2["monte_carlo_conserving"]["quantiles"], "t", round(time.time() - t0))

# ------------------------------------------------------------------ (D) uncertainty-aware sizing (2024, conserving)
comp = rob["array_composition"]; r_mid = comp["main"]["pct_per_yr"] / 100
GRID = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80, 95, 117]   # units of 6 kWp; 117 units = whole 702 kWp plant
DES2 = {"low_R_continuous": dict(R="Rc", mode=0, d="dc", G0b="G0"), "TL_startup": dict(R="Rs", mode=1, d="ds", G0b="G0s"),
        "TL_continuous": dict(R="Rs", mode=0, d="ds", G0b="G0s")}
# 1,000 draws per design and condition with common random numbers: draw i uses the same parameters, allocation weights, month weights and
# block offsets for every block size, design and condition (generator seeded with (1303, i)). String monitors are of the 1100 V class
# (R_b log-uniform 36.7-100 kOhm).
NS = 1000; srows = []; t0 = time.time()
DR = []
for i in range(NS):
    rg = np.random.default_rng([1303, i])
    pr = draw_params(rg, vmax=1100.0); al = float(np.exp(rg.uniform(np.log(0.1), np.log(100.0))))
    pr["beta_ext"] = float(rg.uniform(0.5, 1.5))
    DR.append(dict(pr=pr, w=weights("dirichlet", al, rg), wmon=month_weights(rg), off={kk: int(rg.integers(0, kk)) for kk in GRID}))
def size_loss(ctx, dr, des, kk, Fv):
    pr = dr["pr"]
    R_ = pr["R_central"] if des["R"] == "Rc" else pr["R_string"]; d_ = pr["d_central"] if des["d"] == "dc" else pr["d_string"]
    G0b = pr["G0"] if des["G0b"] == "G0" else pr["G0_string"]
    return sys_loss(ctx, dr["w"], kk, 0 if kk >= 117 else dr["off"][kk], R_, des["mode"], d_, G0b, G0s=pr["G0"], base=pr["baseline"], F=Fv, wmon=dr["wmon"])
for i, dr in enumerate(DR):
    ctx = make_ctx(m24, bext=dr["pr"]["beta_ext"])
    for cond_, Fv in [("2024", 1.0), ("2030_r_mid", (1 + r_mid) ** 6)]:
        for dn, des in DES2.items():
            for kk in GRID:
                srows.append(dict(cond=cond_, design=dn, draw=i, units=kk, P_kWp=kk * UNIT, loss=size_loss(ctx, dr, des, kk, Fv)))
    if i % 100 == 0: print("sizing draw", i, round(time.time() - t0), flush=True)
sz = pd.DataFrame(srows); sz.to_csv(os.path.join(W, "sizing_curve.csv"), index=False)
from sim_kernels import wilson   # Wilson score interval (unit-tested in tests/)
siz = {}; comp_ = {}; nonmono = {}
for (cond_, dn), g in sz.groupby(["cond", "design"]):
    qtab = g.groupby("P_kWp").loss.quantile([0.5, 0.9, 0.95]).unstack()
    for tgt in [0.5, 1.0, 2.0]:
        pok = g.assign(ok=g.loss <= tgt).groupby("P_kWp").ok.agg(["sum", "count"])
        for q in [0.5, 0.9, 0.95]:
            ok = (pok["sum"] / pok["count"]) >= q   # every candidate block size of the grid is evaluated; feasible set F = {P_b : p(P_b) >= q}
            if not ok.any(): val = "no feasible block size"; at = pok.index[0]
            elif ok.all(): val = "whole plant (702)"; at = pok.index[-1]
            else: val = float(ok.index[ok.values].max()); at = val   # largest admissible candidate block size
            nonmono[f"{dn}|{cond_}|{tgt}|q{q}"] = bool(ok.any() and (~ok).any() and ok.index[ok.values].max() > ok.index[~ok.values].min())   # an infeasible size below a feasible one
            siz[f"{dn}|{cond_}|{tgt}|q{q}"] = val
            comp_[f"{dn}|{cond_}|{tgt}|q{q}"] = dict(P_kWp=float(at), p_comply=float(pok.loc[at, "sum"] / pok.loc[at, "count"]),
                                                     wilson95=wilson(int(pok.loc[at, "sum"]), int(pok.loc[at, "count"])))
    siz[f"{dn}|{cond_}|quantile_curve"] = {str(int(P)): [float(v) for v in qtab.loc[P]] for P in qtab.index}
# stability of the sizing result: the same rule on the first 100, 250 and 500 draws
stab = {}
for n in [100, 250, 500, 1000]:
    g = sz[(sz.cond == "2024") & (sz.draw < n)]
    for dn in DES2:
        pok = (g[g.design == dn].assign(ok=lambda s: s.loss <= 1.0).groupby("P_kWp").ok.mean())
        for q in [0.5, 0.9, 0.95]:
            ok = pok >= q
            stab[f"{dn}|q{q}|n{n}"] = "no feasible block size" if not ok.any() else ("whole plant (702)" if ok.all() else float(ok.index[ok.values].max()))
R2["sizing_uncertainty"] = dict(n_draws=NS, common_random_numbers=True, string_voltage_class_V=1100, grid_kWp=[u * UNIT for u in GRID], table=siz,
                                compliance=comp_, stability_1pct_2024=stab, feasible_set_not_contiguous=nonmono, beta_ext_range=[0.5, 1.5])
# boundary refinement: 10,000 draws (seeds (1303, 99, i)) for the designs/sizes closest to the 90% boundary, 1% target, 2024 leakage
REF = [("TL_startup", 1), ("TL_startup", 2), ("low_R_continuous", 80), ("low_R_continuous", 95)]; NR = 10000; okc = {f"{a}|{b}": 0 for a, b in REF}
for i in range(NR):
    rg = np.random.default_rng([1303, 99, i])
    pr = draw_params(rg, vmax=1100.0); al = float(np.exp(rg.uniform(np.log(0.1), np.log(100.0)))); pr["beta_ext"] = float(rg.uniform(0.5, 1.5))
    dr = dict(pr=pr, w=weights("dirichlet", al, rg), wmon=month_weights(rg), off={kk: int(rg.integers(0, kk)) for kk in GRID})
    ctx = make_ctx(m24, bext=pr["beta_ext"])
    for dn, kk in REF: okc[f"{dn}|{kk}"] += int(size_loss(ctx, dr, DES2[dn], kk, 1.0) <= 1.0)
    if i % 1000 == 0: print("refine", i, round(time.time() - t0), flush=True)
R2["sizing_uncertainty"]["boundary_refinement"] = {k: dict(P_kWp=float(int(k.split('|')[1]) * UNIT), n=NR, p_comply=v / NR, wilson95=wilson(v, NR)) for k, v in okc.items()}
print(R2["sizing_uncertainty"]["boundary_refinement"])
print({k: v for k, v in siz.items() if "curve" not in k}); print(stab)

# ------------------------------------------------------------------ (E) switching model on a common data set
off_as = sim(GLEAK, 1000.0 / R_T, 1000.0 / R_C, 0, 0, DAY, PB[MAIN])
obs_ev = (cls_trip | cls_gate).values; obs_err = (x.ErrNo == 3501).values
dl = (x.I > 20).values; per = (pd.Series(KWP) != pd.Series(KWP).shift()).cumsum().values
def prf(sim_, obs, m):
    tp = np.sum(sim_ & obs & m); fp = np.sum(sim_ & ~obs & m); fn = np.sum(~sim_ & obs & m)
    P = tp / max(tp + fp, 1); Rr = tp / max(tp + fn, 1)
    return dict(precision=float(P), recall=float(Rr), F1=float(2 * P * Rr / max(P + Rr, 1e-12)), n_obs=int(np.sum(obs & m)), n_sim=int(np.sum(sim_ & m)))
sw = {"all_steps|ErrNo3501": prf(off_as, obs_err, np.ones(len(x), bool)), "all_steps|events": prf(off_as, obs_ev, np.ones(len(x), bool)),
      "daylight|ErrNo3501": prf(off_as, obs_err, dl), "daylight|events": prf(off_as, obs_ev, dl)}
sw["daylight_events_by_year"] = {int(y): prf(off_as, obs_ev, dl & (YR == y)) for y in yrs}
pp = []
for pid in np.unique(per):
    m = per == pid
    if m.sum() < 288 * 20: continue
    pp.append(dict(period=int(pid), kWp=float(KWP[m][0]), start=str(x.t[m].min().date()), end=str(x.t[m].max().date()), **prf(off_as, obs_ev, dl & m)))
sw["daylight_events_by_capacity_period"] = pp
sw["note"] = "thresholds R_T, R_C estimated from the 2024 1-min log; 2021-2023 are out-of-sample for the threshold estimate"
R2["switching_agreement"] = sw
print("switch", {k: v for k, v in sw.items() if "|" in k})

# ------------------------------------------------------------------ (F) conductance floor sensitivity
d = attach_capacity(load_inv5()); valid = d.Riso.between(0.1, 1000)
d["raw"] = d.Gleak - G0; d["day"] = d.t.dt.normalize(); d["h"] = d.t.dt.hour + d.t.dt.minute / 60
v = d[valid]
flo = dict(n_valid=int(len(v)), share_le_0p01=float((v.raw <= 0.01).mean()), share_le_0=float((v.raw <= 0).mean()),
           share_le_0p01_afternoon_dry=float((v[(v.h >= 14) & (v.h < 17) & v.t.dt.month.isin([1, 2, 3])].raw <= 0.01).mean()),
           share_le_0p01_dawn_wet=float((v[(v.h >= 4) & (v.h < 10) & v.t.dt.month.isin([7, 8, 9])].raw <= 0.01).mean()))
dg = pd.read_csv(os.path.join(W, "daily_g.csv"), parse_dates=["day"], index_col="day")
e = load_era5(); rh = e.RH.clip(upper=100)
TAUS = [1, 3, 6, 12, 24, 48, 168]
def growth(s, col):
    return growth_boot(s, col)   # common.py: same bootstrap as s06/s11, so identical specifications give identical CIs
fl = {}
for lab, fv in [("floor_0.001", 0.001), ("floor_0.01", 0.01), ("floor_0.1", 0.1), ("drop_le_0.01", None)]:
    vv = v.copy()
    vv["Garr"] = vv.raw.clip(lower=fv) if fv is not None else vv.raw.where(vv.raw > 0.01)
    gaft = vv[(vv.h >= 14) & (vv.h < 17) & (vv.Pac > 5)].groupby("day").Garr.median()
    gdawn = vv[(vv.h >= 4) & (vv.h < 10)].groupby("day").Garr.max()
    dd = dg[["kWp", "good", "moy", "yr", "month"]].copy(); dd["g_aft"] = gaft.reindex(dd.index) / dd.kWp; dd["g_dawn"] = gdawn.reindex(dd.index) / dd.kWp
    wet = dd[dd.good & dd.moy.isin([7, 8, 9]) & (dd.yr >= 2020) & (dd.g_dawn > 0)]
    dry = dd[dd.good & dd.moy.isin([1, 2, 3]) & (dd.yr >= 2020) & (dd.g_aft > 0)]
    hh = vv[vv.kWp_log > 0].set_index("t")[["Garr", "kWp_log"]].resample("1h").mean().join(e[["RH"]], how="inner").dropna()
    hh = hh[(hh.index.year >= 2021) & (hh.index.year <= 2024)]
    hh["lg"] = np.log(hh.Garr / hh.kWp_log); hh["hr"] = hh.index.hour; hh["yr"] = hh.index.year
    for t_ in TAUS: hh[f"RH_{t_}"] = rh.ewm(alpha=1 - np.exp(-1 / t_), adjust=False).mean().reindex(hh.index)
    loyo = {}
    for t_ in TAUS:
        rr = []
        for y in sorted(hh.yr.unique()):
            tr, te = hh[hh.yr != y], hh[hh.yr == y]
            pr_ = smf.ols(f"lg ~ RH_{t_} + C(hr)", tr).fit().predict(te)
            rr.append(1 - np.sum((te.lg - pr_) ** 2) / np.sum((te.lg - te.lg.mean()) ** 2))
        loyo[t_] = float(np.mean(rr))
    bt = max(loyo, key=loyo.get)
    dt_ = growth(dry, "g_aft")
    fl[lab] = dict(wet_dawn_trend=growth(wet, "g_dawn"), dry_aft_trend=dt_, best_t_m=int(bt), loyo_r2_best=loyo[bt], loyo_r2_by_tm=loyo,
                   dry_TOST_5pct_equivalent=bool(dt_["ci90"][0] > -5 and dt_["ci90"][1] < 5), n_hours=int(len(hh)))
    print(lab, round(fl[lab]["wet_dawn_trend"]["pct_per_yr"], 1), round(dt_["pct_per_yr"], 1), dt_["ci90"], bt, round(loyo[bt], 3))
flo["sensitivity"] = fl
R2["conductance_floor"] = flo

# ------------------------------------------------------------------ (G) early warning metrics
pdf = pd.read_csv(os.path.join(W, "forecast_pred.csv"), parse_dates=[0], index_col=0)
rl = pd.read_csv(os.path.join(W, "forecast_rolling.csv"), parse_dates=["day"])
def calib(y, p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4); lp = np.log(p / (1 - p))
    m = sm.GLM(np.asarray(y), sm.add_constant(lp), family=sm.families.Binomial()).fit()
    return float(m.params[1]), float(m.params[0])
def metrics(y, p, pc):
    y = np.asarray(y); p = np.asarray(p, float); pc = np.asarray(pc, float)
    sl, ic = calib(y, p)
    return dict(auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)), brier=float(brier_score_loss(y, np.clip(p, 0, 1))),
                bss=float(1 - brier_score_loss(y, np.clip(p, 0, 1)) / brier_score_loss(y, pc)), calib_slope=sl, calib_intercept=ic, base_rate=float(y.mean()), n=int(len(y)))
def boot(df, ycol, pcol, ccol, nb=1000, rg=rng2):
    mk = (df.index.year * 12 + df.index.month).values; uk = np.unique(mk); idx = {k: np.where(mk == k)[0] for k in uk}; out_ = []
    for _ in range(nb):
        ii = np.concatenate([idx[k] for k in rg.choice(uk, len(uk))]); s = df.iloc[ii]
        if s[ycol].nunique() < 2: continue
        out_.append([roc_auc_score(s[ycol], s[pcol]), average_precision_score(s[ycol], s[pcol]),
                     1 - brier_score_loss(s[ycol], s[pcol].clip(0, 1)) / brier_score_loss(s[ycol], s[ccol])])
    a = np.array(out_); return dict(auc=[float(np.percentile(a[:, 0], 2.5)), float(np.percentile(a[:, 0], 97.5))],
                                    pr_auc=[float(np.percentile(a[:, 1], 2.5)), float(np.percentile(a[:, 1], 97.5))],
                                    bss=[float(np.percentile(a[:, 2], 2.5)), float(np.percentile(a[:, 2], 97.5))])
ew = {"loyo": {}, "rolling": {}}
for k in ["riso_only", "weather_only", "full"]:
    ew["loyo"][k] = {**metrics(pdf.y, pdf[k], pdf.climatology), "ci": boot(pdf, "y", k, "climatology")}
rw = rl.pivot_table(index="day", columns="model", values="p").join(rl.groupby("day").y.first())
for k in ["riso_only", "full"]:
    ew["rolling"][k] = {**metrics(rw.y, rw[k], rw.climatology), "ci": boot(rw, "y", k, "climatology")}
# rolling selection of the evening R_iso cut (train: previous 365 days, rule: recall >= 0.8 with lowest false-alarm rate)
cuts = np.geomspace(2, 200, 60); rr = []
for ms in pd.date_range("2022-01-01", "2024-12-01", freq="MS"):
    te = pdf[(pdf.index >= ms) & (pdf.index < ms + pd.offsets.MonthBegin(1))]
    tr = pdf[(pdf.index < ms) & (pdf.index >= ms - pd.Timedelta("365D"))]
    if len(te) == 0 or tr.y.sum() < 3: continue
    best = None
    for c in cuts:
        a = tr.riso_eve < c; rec_ = a[tr.y == 1].mean(); far = a[tr.y == 0].mean()
        if rec_ >= 0.8 and (best is None or far < best[1]): best = (c, far)
    if best is None: continue
    rr += [dict(day=i, cut=best[0], alarm=bool(r_ < best[0]), y=int(yy)) for i, r_, yy in zip(te.index, te.riso_eve, te.y)]
rr = pd.DataFrame(rr)
ew["rolling_cut"] = dict(n=int(len(rr)), cut_median=float(rr.cut.median()), cut_range=[float(rr.cut.min()), float(rr.cut.max())],
                         recall=float(rr.alarm[rr.y == 1].mean()), false_alarm_rate=float(rr.alarm[rr.y == 0].mean()),
                         precision=float(rr.y[rr.alarm].mean()), base_rate=float(rr.y.mean()))
R2["early_warning"] = ew
print("EW", ew["rolling_cut"], {k: round(v["pr_auc"], 3) for k, v in ew["rolling"].items()})
save_json(R2, "review2.json")
