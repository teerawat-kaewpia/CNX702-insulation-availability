"""s18c - Combined variant V6 = V1 + V2 + V3 + V4 (eighth internal review: V5 of s18 does not include the gap reset V4).

Same draws as s18 (paired Monte Carlo: seeds (1818, i); sizing: seeds (1303, 99, i)), evaluated under V0 again (to verify that this script
reproduces s18 exactly) and under V6. Adds "combined_V6" to results/simulator_checks.json and writes work/s18c_paired_mc.csv.
"""
import os, time
import numpy as np, pandas as pd
from avail_core import *
from cons_core import *
import sim_kernels

VAR = {"V0_original": dict(cont_reset=True, requal=False, timebased=False, gap_reset=0),
       "V6_V1+V2+V3+V4": dict(cont_reset=False, requal=True, timebased=True, gap_reset=6)}
def use(v): sim_kernels.SIMOPT.update(VAR[v])
UMM = (UM - 1) % 12
STRAT = {m: np.where(UMM == m)[0] for m in range(12)}
def month_weights(rg):                       # identical to s13/s18
    wm = np.zeros(len(UM))
    for m, ii in STRAT.items():
        if len(ii): wm += np.bincount(rg.choice(ii, len(ii)), minlength=len(UM))
    return wm
def draw_params(rg, vmax=None):              # identical to s13/s18
    vm = float(rg.choice([1000.0, 1100.0])) if vmax is None else float(vmax)
    return dict(beta=rg.uniform(0.0, 1.5), G0=rg.uniform(0, G0), G0_string=rg.uniform(0, G0), R_central=rg.uniform(1.16, 1.48), V_max=vm,
                R_string=float(np.exp(rg.uniform(np.log(vm / 30), np.log(100.0)))), ILR=rg.uniform(1.1, 1.4),
                d_central=int(rg.integers(0, 2)), d_string=int(rg.integers(0, 2)), baseline=BASE[rg.integers(0, 3)])
MCK = ["central_702", "central_per_array", "string_100", "string_50", "string_25", "string_100_cont"]
NMC = int(os.environ.get("CNX702_S18_N", "10000")); rows = []; t0 = time.time()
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
        use(v); row = dict(draw=i, variant=v)
        for k in MCK:
            kk, o = offs[k]
            if k.startswith("string"):
                row[k] = ca_loss(k, w, o, ctx=ctx, k=kk, R=pr["R_string"], d=pr["d_string"], G0b=pr["G0_string"], G0s=pr["G0"], base=pr["baseline"], wmon=wmon)
            else:
                row[k] = ca_loss(k, w, o, ctx=ctx, R=pr["R_central"], d=pr["d_central"], G0s=pr["G0"], base=pr["baseline"], wmon=wmon)
        rows.append(row)
    if i % 1000 == 0: print("mc", i, round(time.time() - t0), flush=True)
use("V0_original")
mc = pd.DataFrame(rows); mc.to_csv(os.path.join(W, "s18c_paired_mc.csv"), index=False)
s18 = pd.read_csv(os.path.join(W, "s18_paired_mc.csv"))
b18 = s18[s18.variant == "V0_original"].set_index("draw")[MCK]; b = mc[mc.variant == "V0_original"].set_index("draw")[MCK]
reprod = float((b - b18.loc[b.index]).abs().max().max())
g = mc[mc.variant == "V6_V1+V2+V3+V4"].set_index("draw")
res = {k: dict(q05=float(g[k].quantile(0.05)), q50=float(g[k].median()), q95=float(g[k].quantile(0.95)),
               paired_diff_median=float((g[k] - b[k]).median()), paired_diff_q95=float((g[k] - b[k]).quantile(0.95)),
               paired_diff_max=float((g[k] - b[k]).max()), share_changed=float(((g[k] - b[k]).abs() > 1e-9).mean())) for k in MCK}
res["ratio_of_medians_string100_central"] = float(g.string_100.median() / g.central_702.median())
res["P_string100_gt_central702"] = float((g.string_100 > g.central_702).mean())

m24 = YR == 2024
GRID = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80, 95, 117]
FINE_LR = list(range(60, 97)); FINE_TL = [1, 2, 3]; EXTRA = [k for k in FINE_LR + FINE_TL if k not in GRID]
DES2 = {"low_R_continuous": dict(R="Rc", mode=0, d="dc", G0b="G0"), "TL_startup": dict(R="Rs", mode=1, d="ds", G0b="G0s"),
        "TL_continuous": dict(R="Rs", mode=0, d="ds", G0b="G0s")}
def size_loss(ctx, dr, des, kk, Fv):         # identical to s13/s16/s18
    pr = dr["pr"]
    R_ = pr["R_central"] if des["R"] == "Rc" else pr["R_string"]; d_ = pr["d_central"] if des["d"] == "dc" else pr["d_string"]
    G0b = pr["G0"] if des["G0b"] == "G0" else pr["G0_string"]
    return sys_loss(ctx, dr["w"], kk, 0 if kk >= 117 else dr["off"][kk], R_, des["mode"], d_, G0b, G0s=pr["G0"], base=pr["baseline"], F=Fv, wmon=dr["wmon"])
EVAL = [("low_R_continuous", 78), ("low_R_continuous", 79), ("low_R_continuous", 80), ("TL_startup", 1), ("TL_startup", 2), ("TL_continuous", 1)]
NR = int(os.environ.get("CNX702_S18_NR", "10000")); ok = {f"{a}|{b_}": 0 for a, b_ in EVAL}; t0 = time.time()
use("V6_V1+V2+V3+V4")
for i in range(NR):
    rg = np.random.default_rng([1303, 99, i])
    pr = draw_params(rg, vmax=1100.0); al = float(np.exp(rg.uniform(np.log(0.1), np.log(100.0)))); pr["beta_ext"] = float(rg.uniform(0.5, 1.5))
    dr = dict(pr=pr, w=weights("dirichlet", al, rg), wmon=month_weights(rg), off={kk: int(rg.integers(0, kk)) for kk in GRID})
    dr["off"].update({kk: int(rg.integers(0, kk)) for kk in EXTRA})
    ctx = make_ctx(m24, bext=pr["beta_ext"])
    for dn, kk in EVAL: ok[f"{dn}|{kk}"] += int(size_loss(ctx, dr, DES2[dn], kk, 1.0) <= 1.0)
    if i % 1000 == 0: print("size", i, round(time.time() - t0), flush=True)
use("V0_original")
siz = {k: dict(P_kWp=float(int(k.split("|")[1]) * UNIT), p_comply=c / NR, wilson95=wilson(c, NR)) for k, c in ok.items()}
sc = load_json("simulator_checks.json")
sc["combined_V6"] = dict(definition=VAR["V6_V1+V2+V3+V4"], n=NMC, reproduces_s18_V0_max_abs_diff=reprod, paired_mc=res, sizing=siz)
save_json(sc, "simulator_checks.json")
print("reprod", reprod, {k: round(v["q50"], 3) for k, v in res.items() if isinstance(v, dict)}, {k: v["p_comply"] for k, v in siz.items()})
