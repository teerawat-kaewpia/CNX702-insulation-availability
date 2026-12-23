"""s20d - Held-out-year sizing test with 10,000 draws, independent design/test bootstraps and a common-season variant (sixteenth review;
existing data only).

Extends s20c: (1) 10,000 draws; draw i uses generator (1303, i) exactly as s20c/s13, so the first 1,000 draws are identical to s20c (checked);
(2) every candidate block size in whole strings near the boundaries (1.16 kOhm continuous: 60-117 strings = 360-702 kWp; 36.7 kOhm start-up
and continuous: 1-8 strings); (3) the per-month loss numerators come from one simulation per draw and size (sim_kernels.sys_num_month_core),
so that month weights can be applied afterwards; (4) month weights:
    shared       - the s13 month bootstrap (one resample of calendar-month strata over all years, as in s20c);
    independent  - separate stratified month bootstraps of the design period and of the test period (separate generators (2017, i, role, .));
    common       - as independent, restricted to the calendar months observed in every year 2021-2024 (same seasonal composition);
(5) selection rules on the design period: point (P >= 0.9) and conservative (Wilson lower bound of P >= 0.9, as in Table S15c).
Usage: py s20d_heldout_refine.py [n_draws=10000] [n_processes=8]
Output: results/heldout_refine.json, work/heldout_refine_months.npz
"""
import numpy as np, pandas as pd, time, sys
from avail_core import *
from cons_core import *
from sim_kernels import wilson, sys_num_month_core, opts

NS = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 8
GRID = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80, 95, 117]        # s20c grid: offsets drawn in this order
SIZES = {"low_R_continuous": list(range(60, 118)), "TL_startup": list(range(1, 9)), "TL_continuous": list(range(1, 9))}
DES2 = {"low_R_continuous": dict(R="Rc", mode=0, d="dc", G0b="G0"), "TL_startup": dict(R="Rs", mode=1, d="ds", G0b="G0s"),
        "TL_continuous": dict(R="Rs", mode=0, d="ds", G0b="G0s")}
UMM = (UM - 1) % 12; UMY = (UM - 1) // 12
STRAT = {m: np.where(UMM == m)[0] for m in range(12)}
YEARS = [2021, 2022, 2023, 2024]
msk = np.isin(YR, YEARS)
NM = len(UM)
have = np.bincount(MIDX[msk], minlength=NM) > 0
present = {y: set(int(UMM[j]) for j in range(NM) if have[j] and UMY[j] == y) for y in YEARS}
COMMON = sorted(set.intersection(*present.values()))


def month_weights(rg):                       # identical to s13 / s20c
    wm = np.zeros(len(UM))
    for m, ii in STRAT.items():
        if len(ii): wm += np.bincount(rg.choice(ii, len(ii)), minlength=len(UM))
    return wm


def draw_params(rg, vmax=None):              # identical to s13 / s20c
    vm = float(rg.choice([1000.0, 1100.0])) if vmax is None else float(vmax)
    return dict(beta=rg.uniform(0.0, 1.5), G0=rg.uniform(0, G0), G0_string=rg.uniform(0, G0), R_central=rg.uniform(1.16, 1.48), V_max=vm,
                R_string=float(np.exp(rg.uniform(np.log(vm / 30), np.log(100.0)))), ILR=rg.uniform(1.1, 1.4),
                d_central=int(rg.integers(0, 2)), d_string=int(rg.integers(0, 2)), baseline=BASE[rg.integers(0, 3)])


def run_chunk(ids):
    nums = {dn: np.zeros((len(ids), len(s), NM), np.float32) for dn, s in SIZES.items()}
    bi = np.zeros(len(ids), np.int8); wsh = np.zeros((len(ids), NM), np.float32)
    for r_, i in enumerate(ids):
        rg = np.random.default_rng([1303, i])
        pr = draw_params(rg, vmax=1100.0); al = float(np.exp(rg.uniform(np.log(0.1), np.log(100.0)))); pr["beta_ext"] = float(rg.uniform(0.5, 1.5))
        w = weights("dirichlet", al, rg); wmon = month_weights(rg); off = {kk: int(rg.integers(0, kk)) for kk in GRID}
        ro = np.random.default_rng([1303, 7, i])
        for dn in SIZES:
            for kk in SIZES[dn]:
                if kk not in off: off[kk] = int(ro.integers(0, kk))
        ctx = make_ctx(msk, bext=pr["beta_ext"])
        p = ctx["PB"][pr["baseline"]]; GA = np.maximum(ctx["G"] - pr["G0"], 0.0) * ctx["SC"]
        bi[r_] = BASE.index(pr["baseline"]); wsh[r_] = wmon
        for dn, des in DES2.items():
            R_ = pr["R_central"] if des["R"] == "Rc" else pr["R_string"]; d_ = pr["d_central"] if des["d"] == "dc" else pr["d_string"]
            G0b = pr["G0"] if des["G0b"] == "G0" else pr["G0_string"]
            for j, kk in enumerate(SIZES[dn]):
                Wm, Cm = block_maps(w, kk, 0 if kk >= 117 else off[kk])
                nums[dn][r_, j] = sys_num_month_core(GA, ctx["LI"], Wm, Cm, float(G0b), 1000.0 / R_, 1000.0 / (R_ * HYST), int(des["mode"]), int(d_),
                                                     ctx["DAY"], p, ctx["MIDX"], NM, ctx["EL"], *opts())
    return ids, bi, wsh, nums


def strat_weights(rg, months_sel):
    """Stratified (calendar-month) bootstrap of the selected months: counts per month index."""
    wv = np.zeros(NM)
    for m in range(12):
        ii = np.where(months_sel & (UMM == m))[0]
        if len(ii): wv += np.bincount(rg.choice(ii, len(ii)), minlength=NM)
    return wv


def main():
    from multiprocessing import Pool
    print("months per year", {y: sorted(m + 1 for m in v) for y, v in present.items()}, "common", [m + 1 for m in COMMON], flush=True)
    NUMS = {dn: np.zeros((NS, len(s), NM), np.float32) for dn, s in SIZES.items()}
    BASEI = np.zeros(NS, np.int8); WSH = np.zeros((NS, NM), np.float32)
    t0 = time.time(); chunks = [list(range(a, min(a + 25, NS))) for a in range(0, NS, 25)]
    with Pool(NPROC) as pool:
        for c, (ids, bi, wsh, nums) in enumerate(pool.imap_unordered(run_chunk, chunks)):
            BASEI[ids] = bi; WSH[ids] = wsh
            for dn in SIZES: NUMS[dn][ids] = nums[dn]
            if c % 20 == 0 or c == len(chunks) - 1: print("chunks", c + 1, "/", len(chunks), round(time.time() - t0), flush=True)
    ctx0 = make_ctx(msk)
    DENM = np.array([np.bincount(ctx0["MIDX"], weights=ctx0["PB"][b] * ctx0["KWP"], minlength=NM) for b in BASE])     # [baseline, month]
    np.savez_compressed(os.path.join(W, "heldout_refine_months.npz"), BASEI=BASEI, WSH=WSH, DENM=DENM, UM=UM,
                        **{f"NUM_{dn}": v for dn, v in NUMS.items()})

    # reproduction of s20c (first 1,000 draws, per-year numerators with the s13 month weights)
    ref = pd.read_csv(os.path.join(W, "heldout_design_losses.csv.gz"))
    dmax = 0.0; ncmp = 0
    for dn, sz in SIZES.items():
        for j, kk in enumerate(sz):
            r_ = ref[(ref.design == dn) & (ref.units == kk) & (ref.draw < min(NS, 1000))]
            if not len(r_): continue
            for y in YEARS:
                ry = r_[r_.year == y].sort_values("draw"); ii = ry.draw.values
                num = (NUMS[dn][ii, j] * WSH[ii] * (UMY == y)).sum(1)
                dmax = max(dmax, float(np.max(np.abs(num - ry.num.values) / np.maximum(ry.num.values, 1e-9)))); ncmp += len(ii)
    print("repro s20c: n", ncmp, "max rel diff", dmax, flush=True)

    def period_losses(years, scheme, role):
        """Loss (%) [draw, size] for each design; role 0 = design period, 1 = test period (separate generator)."""
        sel = np.isin(UMY, years) & have
        if scheme == "common": sel = sel & np.isin(UMM, COMMON)
        if scheme == "shared":
            Wt = WSH * sel
        else:
            Wt = np.array([strat_weights(np.random.default_rng([2017, i, role, years[0], len(years)]), sel) for i in range(NS)])
        den = (DENM[BASEI] * Wt).sum(1)
        return {dn: 100 * (v * Wt[:, None, :]).sum(2) / den[:, None] for dn, v in NUMS.items()}

    PAIRS = [([2021, 2022, 2023], [2024]), ([2021, 2022], [2023]), ([2022, 2023], [2024]), ([2023], [2024])]
    res = []
    for scheme in ["shared", "independent", "common"]:
        for tr, te in PAIRS:
            Ltr, Lte = period_losses(tr, scheme, 0), period_losses(te, scheme, 1)
            for dn, sz in SIZES.items():
                k_ok = (Ltr[dn] <= 1.0).sum(0); p_tr = k_ok / NS; lo_tr = np.array([wilson(int(k), NS)[0] for k in k_ok])
                kt_ok = (Lte[dn] <= 1.0).sum(0); p_te = kt_ok / NS; lo_te = np.array([wilson(int(k), NS)[0] for k in kt_ok])
                r = dict(scheme=scheme, design_years=tr, test_years=te, design=dn,
                         p_design_by_kWp={int(k * UNIT): float(v) for k, v in zip(sz, p_tr)},
                         p_test_by_kWp={int(k * UNIT): float(v) for k, v in zip(sz, p_te)})
                for rule, okv in [("point", p_tr >= 0.9), ("conservative", lo_tr >= 0.9)]:
                    ok = np.where(okv)[0]
                    if not len(ok): r[rule] = None; continue
                    j = int(ok.max()); n_ok = int(kt_ok[j]); lo, hi = wilson(n_ok, NS)
                    r[rule] = dict(size_kWp=float(sz[j] * UNIT), p_design=float(p_tr[j]), p_design_wilson=wilson(int(k_ok[j]), NS),
                                   p_test=n_ok / NS, p_test_wilson=[lo, hi], point_met=bool(n_ok / NS >= 0.9), conservative_met=bool(lo >= 0.9),
                                   at_upper_edge=bool(j == len(sz) - 1))
                okt = np.where(p_te >= 0.9)[0]; okc = np.where(lo_te >= 0.9)[0]
                r["test_optimal_point_kWp"] = float(sz[okt.max()] * UNIT) if len(okt) else None
                r["test_optimal_conservative_kWp"] = float(sz[okc.max()] * UNIT) if len(okc) else None
                res.append(r)
                print(scheme, tr, te, dn, {k: (r[k]["size_kWp"], round(r[k]["p_test"], 3), [round(c, 3) for c in r[k]["p_test_wilson"]]) if r[k] else None
                                           for k in ("point", "conservative")}, r["test_optimal_point_kWp"], r["test_optimal_conservative_kWp"], flush=True)
    save_json(dict(n_draws=NS, common_months=[m + 1 for m in COMMON], months_by_year={y: [m + 1 for m in sorted(v)] for y, v in present.items()},
                   rule="largest whole-string size with P(loss <= 1 %) >= 0.9 (point) or Wilson lower bound >= 0.9 (conservative) on the design period",
                   reproduction_s20c=dict(n_compared=ncmp, max_rel_diff=dmax), sizes_units=SIZES, results=res),
              "heldout_refine.json" if NS >= 10000 else f"heldout_refine_test{NS}.json")


if __name__ == "__main__":
    main()
