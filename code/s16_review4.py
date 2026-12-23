"""s16 - Analyses added for the fourth internal review.

(A) Fine-grid boundary check of the uncertainty-aware block size (1% target, 2024 leakage, q = 0.9): every 6-kWp candidate between 360 and
    576 kWp for the 1.16 kOhm continuous monitor, and 6, 12, 18 kWp for the 36.7 kOhm monitors, each with the same 10,000 independent draws
    (seeds (1303, 99, i), identical to the boundary refinement of s13, so 480 and 570 kWp reproduce s13). Two admissibility rules:
    point estimate p >= 0.9, and the conservative rule Wilson lower bound >= 0.9.
(B) Compliance probability of every candidate size of the s13 sizing grid (1,000 draws; all designs, conditions and targets), exported for
    the repository: results/sizing_compliance_by_size.csv; fine grid: results/sizing_compliance_fine_grid.csv.
(C) Per-array monitoring in the conserving Monte Carlo: unrounded upper quantiles (from work/mc_cons_draws.csv).
Output: results/review4.json
"""
import numpy as np, pandas as pd
from avail_core import *
from cons_core import *

R4 = {}
m24 = YR == 2024
GRID = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80, 95, 117]       # s13 grid (units of 6 kWp)
FINE_LR = list(range(60, 97))                                                        # 360-576 kWp, every 6 kWp
FINE_TL = [1, 2, 3]
EXTRA = [k for k in FINE_LR + FINE_TL if k not in GRID]
DES2 = {"low_R_continuous": dict(R="Rc", mode=0, d="dc", G0b="G0"), "TL_startup": dict(R="Rs", mode=1, d="ds", G0b="G0s"),
        "TL_continuous": dict(R="Rs", mode=0, d="ds", G0b="G0s")}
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
def size_loss(ctx, dr, des, kk, Fv):         # identical to s13
    pr = dr["pr"]
    R_ = pr["R_central"] if des["R"] == "Rc" else pr["R_string"]; d_ = pr["d_central"] if des["d"] == "dc" else pr["d_string"]
    G0b = pr["G0"] if des["G0b"] == "G0" else pr["G0_string"]
    return sys_loss(ctx, dr["w"], kk, 0 if kk >= 117 else dr["off"][kk], R_, des["mode"], d_, G0b, G0s=pr["G0"], base=pr["baseline"], F=Fv, wmon=dr["wmon"])
from sim_kernels import wilson   # Wilson score interval (unit-tested in tests/)

# ------------------------------------------------------------------ (A) fine grid, 10,000 draws
EVAL = [("low_R_continuous", k) for k in FINE_LR] + [(dn, k) for dn in ("TL_startup", "TL_continuous") for k in FINE_TL]
NR = 10000; okc = {f"{a}|{b}": 0 for a, b in EVAL}; import time; t0 = time.time()
for i in range(NR):
    rg = np.random.default_rng([1303, 99, i])
    pr = draw_params(rg, vmax=1100.0); al = float(np.exp(rg.uniform(np.log(0.1), np.log(100.0)))); pr["beta_ext"] = float(rg.uniform(0.5, 1.5))
    dr = dict(pr=pr, w=weights("dirichlet", al, rg), wmon=month_weights(rg), off={kk: int(rg.integers(0, kk)) for kk in GRID})
    dr["off"].update({kk: int(rg.integers(0, kk)) for kk in EXTRA})      # drawn after the s13 stream, so s13 draws are unchanged
    ctx = make_ctx(m24, bext=pr["beta_ext"])
    for dn, kk in EVAL: okc[f"{dn}|{kk}"] += int(size_loss(ctx, dr, DES2[dn], kk, 1.0) <= 1.0)
    if i % 500 == 0: print("fine", i, round(time.time() - t0), flush=True)
fine = []
for k, v in okc.items():
    dn, kk = k.split("|"); lo, hi = wilson(v, NR)
    fine.append(dict(design=dn, units=int(kk), P_kWp=int(kk) * UNIT, n=NR, p_comply=v / NR, wilson_lo=lo, wilson_hi=hi,
                     admissible_point=v / NR >= 0.9, admissible_conservative=lo >= 0.9))
fine = pd.DataFrame(fine); fine.to_csv(os.path.join(R, "sizing_compliance_fine_grid.csv"), index=False)
res = {}
for dn, g in fine.groupby("design"):
    g = g.sort_values("P_kWp")
    pt = g[g.admissible_point]; cv = g[g.admissible_conservative]
    res[dn] = dict(largest_point=float(pt.P_kWp.max()) if len(pt) else None, largest_conservative=float(cv.P_kWp.max()) if len(cv) else None,
                   non_monotone=bool(any(g.admissible_point.values[j] and not g.admissible_point.values[j - 1] for j in range(1, len(g)))),
                   n_sizes=int(len(g)), range_kWp=[float(g.P_kWp.min()), float(g.P_kWp.max())])
R4["fine_grid"] = dict(n_draws=NR, target_pct=1.0, q=0.9, leakage="2024", results=res,
                       table=fine.to_dict(orient="records"))
print(res)

# ------------------------------------------------------------------ (B) compliance by size, s13 grid
sz = pd.read_csv(os.path.join(W, "sizing_curve.csv"))
rows = []
for (cond, dn, P), g in sz.groupby(["cond", "design", "P_kWp"]):
    for tgt in [0.5, 1.0, 2.0]:
        k = int((g.loss <= tgt).sum()); n = int(len(g)); lo, hi = wilson(k, n)
        rows.append(dict(condition=cond, design=dn, P_kWp=P, target_pct=tgt, n=n, p_comply=k / n, wilson_lo=lo, wilson_hi=hi,
                         loss_q50=float(g.loss.quantile(0.5)), loss_q90=float(g.loss.quantile(0.9)), loss_q95=float(g.loss.quantile(0.95))))
pd.DataFrame(rows).to_csv(os.path.join(R, "sizing_compliance_by_size.csv"), index=False)
R4["grid_kWp"] = [u * UNIT for u in GRID]

# ------------------------------------------------------------------ (C) per-array monitoring, conserving model
mcc = pd.read_csv(os.path.join(W, "mc_cons_draws.csv")); pa = mcc.central_per_array
R4["perarray_conserving"] = dict(q95=float(pa.quantile(0.95)), q99=float(pa.quantile(0.99)), max=float(pa.max()), share_zero=float((pa == 0).mean()),
                                 share_gt_0p01=float((pa > 0.01).mean()), n=int(len(pa)))
print(R4["perarray_conserving"])
save_json(R4, "review4.json")
