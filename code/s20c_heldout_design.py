"""s20c - Held-out-year test of the uncertainty-aware block sizing (fifteenth review; existing data only).

The sizing rule of s13 (1 % loss target, compliance probability >= 0.9, conserving model, 1,000 draws with common random numbers; draw i uses
generator seed (1303, i), so the draws are identical to s13) is applied to the leakage record of earlier years ("design"), and the selected block
size is then evaluated, without any change, on a later year ("test"). Losses are computed for every calendar year separately; a multi-year
design period combines the yearly numerators and denominators (the switching state is reset at each day change, so this equals a simulation
over the joined years). Design -> test pairs: 2021-2023 -> 2024 (main), 2021-2022 -> 2023, 2022-2023 -> 2024, 2023 -> 2024 (most recent year only).
Reproduction check: the 2024 losses must equal the s13 sizing curve (work/sizing_curve.csv, condition 2024).
Output: results/heldout_design.json, work/heldout_design_losses.csv
"""
import numpy as np, pandas as pd, time
from avail_core import *
from cons_core import *
from sim_kernels import wilson

GRID = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80, 95, 117]
SIZES = {"low_R_continuous": GRID, "TL_startup": [1, 2, 3, 4, 5, 6, 8, 10, 13], "TL_continuous": [1, 2, 3, 4, 5, 6, 8, 10, 13]}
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
def size_nd(ctx, dr, des, kk):
    """Numerator and denominator of the s13 size_loss (same arguments, F = 1)."""
    pr = dr["pr"]
    R_ = pr["R_central"] if des["R"] == "Rc" else pr["R_string"]; d_ = pr["d_central"] if des["d"] == "dc" else pr["d_string"]
    G0b = pr["G0"] if des["G0b"] == "G0" else pr["G0_string"]
    p = ctx["PB"][pr["baseline"]]; GA = np.maximum(ctx["G"] - pr["G0"], 0.0) * ctx["SC"]
    wt = dr["wmon"][ctx["MIDX"]].astype(float)
    Wm, Cm = block_maps(dr["w"], kk, 0 if kk >= 117 else dr["off"][kk])
    num = sys_num(GA, ctx["LI"], Wm, Cm, float(G0b), 1000.0 / R_, 1000.0 / (R_ * HYST), int(des["mode"]), int(d_), ctx["DAY"], p, wt, ctx["EL"])
    return float(num), float(np.sum(p * ctx["KWP"] * wt))

YEARS = [2021, 2022, 2023, 2024]
NS = 1000; rows = []; t0 = time.time()
for i in range(NS):
    rg = np.random.default_rng([1303, i])
    pr = draw_params(rg, vmax=1100.0); al = float(np.exp(rg.uniform(np.log(0.1), np.log(100.0)))); pr["beta_ext"] = float(rg.uniform(0.5, 1.5))
    dr = dict(pr=pr, w=weights("dirichlet", al, rg), wmon=month_weights(rg), off={kk: int(rg.integers(0, kk)) for kk in GRID})
    for y in YEARS:
        ctx = make_ctx(YR == y, bext=pr["beta_ext"])
        for dn, des in DES2.items():
            for kk in SIZES[dn]:
                num, den = size_nd(ctx, dr, des, kk)
                rows.append((i, y, dn, kk, num, den))
    if i % 100 == 0: print("draw", i, round(time.time() - t0), flush=True)
L = pd.DataFrame(rows, columns=["draw", "year", "design", "units", "num", "den"]); L.to_csv(os.path.join(W, "heldout_design_losses.csv.gz"), index=False)

# reproduction of the s13 2024 sizing curve
sz = pd.read_csv(os.path.join(W, "sizing_curve.csv")); sz = sz[sz.cond == "2024"]
l24 = L[L.year == 2024].assign(loss=lambda d: 100 * d.num / d.den)
mg = l24.merge(sz, on=["draw", "design", "units"], suffixes=("", "_s13"))
repro = dict(n_compared=int(len(mg)), max_abs_diff_pp=float((mg.loss - mg.loss_s13).abs().max()))
print("repro", repro)

def period_loss(years):
    g = L[L.year.isin(years)].groupby(["draw", "design", "units"])[["num", "den"]].sum()
    return (100 * g.num / g.den).rename("loss").reset_index()
def admissible(pl, dn, q=0.9, tgt=1.0):
    g = pl[pl.design == dn].assign(ok=lambda d: d.loss <= tgt).groupby("units").ok.agg(["sum", "count"])
    p = g["sum"] / g["count"]; ok = p[p >= q]
    return (int(ok.index.max()) if len(ok) else None), p
PAIRS = [([2021, 2022, 2023], [2024]), ([2021, 2022], [2023]), ([2022, 2023], [2024]), ([2023], [2024])]
res = []
for tr, te in PAIRS:
    pl_tr, pl_te = period_loss(tr), period_loss(te)
    for dn in DES2:
        k_tr, p_tr = admissible(pl_tr, dn); k_te, p_te = admissible(pl_te, dn)
        r = dict(design_years=tr, test_years=te, design=dn, size_design_kWp=None if k_tr is None else k_tr * UNIT,
                 size_test_optimal_kWp=None if k_te is None else k_te * UNIT)
        if k_tr is not None:
            n_ok = int((pl_te[(pl_te.design == dn) & (pl_te.units == k_tr)].loss <= 1.0).sum())
            lo, hi = wilson(n_ok, NS)
            q_tr = float(pl_tr[(pl_tr.design == dn) & (pl_tr.units == k_tr)].loss.quantile(0.9))
            q_te = float(pl_te[(pl_te.design == dn) & (pl_te.units == k_tr)].loss.quantile(0.9))
            r.update(p_comply_design=float(p_tr.loc[k_tr]), p_comply_test=n_ok / NS, p_comply_test_wilson=[lo, hi], target_met_test=bool(n_ok / NS >= 0.9),
                     q90_loss_design_pct=q_tr, q90_loss_test_pct=q_te)
        r["p_comply_test_by_size"] = {int(k * UNIT): float(v) for k, v in p_te.items()}
        r["p_comply_design_by_size"] = {int(k * UNIT): float(v) for k, v in p_tr.items()}
        res.append(r)
        print(tr, te, dn, r.get("size_design_kWp"), r.get("p_comply_test"), r.get("size_test_optimal_kWp"), flush=True)
save_json(dict(n_draws=NS, rule="largest size with P(loss <= 1 %) >= 0.9, conserving model, 2021-2024 per-year losses", reproduction_s13_2024=repro,
               pairs=res), "heldout_design.json")
