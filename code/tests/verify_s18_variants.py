"""verify_s18_variants - independent check of the protection-logic variants V0-V5 (eighth internal review, item 4). Needs the plant data.

(A) A reference simulator written from the definitions (absolute step time and delay anchors instead of the kernel's countdown) is
    compared record by record with sim_kernels.sim_core and sys_num_core on the real 5-min record, for both monitoring modes, delays of
    0-12 records, several block sizes and thresholds, and every variant.
(B) Selected paired draws of s18 are recomputed from their seeds and compared with work/s18_paired_mc.csv.
(C) The summary statistics in results/simulator_checks.json are recomputed from the CSV.
Run from code/:  py tests/verify_s18_variants.py
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd
from avail_core import *
from cons_core import *
import sim_kernels
from sim_kernels import sim_core, sys_num_core

VAR = {"V0_original": dict(cont_reset=True, requal=False, timebased=False, gap_reset=0),
       "V1_carry_over_midnight": dict(cont_reset=False, requal=False, timebased=False, gap_reset=0),
       "V2_requalify_during_delay": dict(cont_reset=True, requal=True, timebased=False, gap_reset=0),
       "V3_time_based_delay": dict(cont_reset=True, requal=False, timebased=True, gap_reset=0),
       "V4_reset_after_30min_gap": dict(cont_reset=True, requal=False, timebased=False, gap_reset=6),
       "V5_V1+V2+V3": dict(cont_reset=False, requal=True, timebased=True, gap_reset=0)}
FAIL = []
def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info else "")); (None if ok else FAIL.append(name))

def reference(Gb, Gt, Gc, mode, d, day, p, tstep, cont_reset, requal, timebased, gap_reset):
    """Definition-level simulator. A delay that starts at record j (anchor) keeps the block offline at record i while
    i - j < d (delay in records) or tstep[i] - tstep[j] < d (delay in elapsed 5-min steps)."""
    n = len(Gb); off = np.zeros(n, bool)
    tripped = started = False; anchor = None; prevday = None
    def in_delay(i):
        if anchor is None: return False
        j = anchor
        return (tstep[i] - tstep[j] < d) if timebased else (i - j < d)
    for i in range(n):
        gap = 1 if i == 0 else tstep[i] - tstep[i - 1]
        if day[i] != prevday:
            if cont_reset or mode == 1: tripped = started = False; anchor = None
            prevday = day[i]
        if gap_reset and gap >= gap_reset: tripped = started = False; anchor = None
        if mode == 0:
            if tripped:
                if Gb[i] < Gc: tripped = False; anchor = i
            elif Gb[i] > Gt:
                tripped = True; anchor = None
            off[i] = tripped or in_delay(i)
        else:
            if requal and started and in_delay(i) and Gb[i] > Gt: started = False; anchor = None
            if not started and p[i] > 0 and Gb[i] < Gt: started = True; anchor = i
            off[i] = (not started) or in_delay(i)
    return off

# ---------------------------------------------------------------- (A) kernel vs reference on the real record
TSTEP = np.cumsum(EL); P = PB[MAIN]
CASES = [("central 702 kWp, 1.16 kOhm", GLEAK, 1000.0 / R_T, 1000.0 / R_C),
         ("100 kW block, 36.7 kOhm", 2.0 + GLEAK * 0.18, 1000.0 / 36.7, 1000.0 / (36.7 * HYST)),
         ("25 kW block, 36.7 kOhm", 2.0 + GLEAK * 0.045, 1000.0 / 36.7, 1000.0 / (36.7 * HYST))]
nA = 0
for v, o in VAR.items():
    for lab, Gb, Gt, Gc in CASES:
        for mode in (0, 1):
            for d in (0, 1, 3, 6, 12):
                a = sim_core(np.asarray(Gb, float), Gt, Gc, mode, d, DAY, P, EL, o["cont_reset"], o["requal"], o["timebased"], o["gap_reset"])
                b = reference(Gb, Gt, Gc, mode, d, DAY, P, TSTEP, **o)
                nd = int((a != b).sum()); nA += 1
                if nd: check(f"A {v} | {lab} | mode {mode} | d {d}", False, f"{nd} records differ")
                # sys_num_core with one block holding all weight = the same switching on that block
                Wm = np.ones((1, 1)); Cm = np.ones((1, 1)); LI = np.zeros(len(Gb), np.int64)
                num = sys_num_core(np.asarray(Gb, float), LI, Wm, Cm, 0.0, Gt, Gc, mode, d, DAY, P, np.ones(len(Gb)), EL,
                                   o["cont_reset"], o["requal"], o["timebased"], o["gap_reset"])
                if abs(num - float((P * b).sum())) > 1e-6 * max(1.0, num): check(f"A sys_num {v} | {lab} | mode {mode} | d {d}", False)
check(f"A: sim_core and sys_num_core equal the reference simulator in all {nA} variant/case/mode/delay combinations", not any(f.startswith("A") for f in FAIL))
# the variants must actually do something on the record (otherwise the check would be vacuous)
for v in ["V1_carry_over_midnight", "V2_requalify_during_delay", "V3_time_based_delay", "V4_reset_after_30min_gap"]:
    o = VAR[v]; base = VAR["V0_original"]; ch = 0
    for lab, Gb, Gt, Gc in CASES:
        for mode in (0, 1):
            for d in (6, 12):
                ch += int((reference(Gb, Gt, Gc, mode, d, DAY, P, TSTEP, **o) != reference(Gb, Gt, Gc, mode, d, DAY, P, TSTEP, **base)).sum())
    print(f"   {v}: records changed vs V0 over the cases with d = 6, 12: {ch:,}")

# ---------------------------------------------------------------- (B) recompute selected s18 draws
UMM = (UM - 1) % 12; STRAT = {m: np.where(UMM == m)[0] for m in range(12)}
def month_weights(rg):
    wm = np.zeros(len(UM))
    for m, ii in STRAT.items():
        if len(ii): wm += np.bincount(rg.choice(ii, len(ii)), minlength=len(UM))
    return wm
def draw_params(rg, vmax=None):
    vm = float(rg.choice([1000.0, 1100.0])) if vmax is None else float(vmax)
    return dict(beta=rg.uniform(0.0, 1.5), G0=rg.uniform(0, G0), G0_string=rg.uniform(0, G0), R_central=rg.uniform(1.16, 1.48), V_max=vm,
                R_string=float(np.exp(rg.uniform(np.log(vm / 30), np.log(100.0)))), ILR=rg.uniform(1.1, 1.4),
                d_central=int(rg.integers(0, 2)), d_string=int(rg.integers(0, 2)), baseline=BASE[rg.integers(0, 3)])
MCK = ["central_702", "central_per_array", "string_100", "string_50", "string_25", "string_100_cont"]
csv = pd.read_csv(os.path.join(W, "s18_paired_mc.csv")).set_index(["draw", "variant"])
# draws where a variant changed something, plus the first and last draws
chg = csv[MCK].unstack("variant"); diffs = {v: (chg.xs(v, axis=1, level=1) - chg.xs("V0_original", axis=1, level=1)).abs().max(axis=1) for v in VAR if v != "V0_original"}
pick = sorted(set([0, 1, int(chg.index.max())] + [int(s.idxmax()) for s in diffs.values()]))
maxdiff = 0.0
for i in pick:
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
        sim_kernels.SIMOPT.update(VAR[v])
        for k in MCK:
            kk, o = offs[k]
            if k.startswith("string"):
                val = ca_loss(k, w, o, ctx=ctx, k=kk, R=pr["R_string"], d=pr["d_string"], G0b=pr["G0_string"], G0s=pr["G0"], base=pr["baseline"], wmon=wmon)
            else:
                val = ca_loss(k, w, o, ctx=ctx, R=pr["R_central"], d=pr["d_central"], G0s=pr["G0"], base=pr["baseline"], wmon=wmon)
            maxdiff = max(maxdiff, abs(val - csv.loc[(i, v), k]))
sim_kernels.SIMOPT.update(VAR["V0_original"])
check(f"B: draws {pick} recomputed from their seeds equal s18_paired_mc.csv for all variants", maxdiff < 1e-9, f"max |diff| {maxdiff:.2e} pp")

# ---------------------------------------------------------------- (C) JSON summary from the CSV
sc = json.load(open(os.path.join(R, "simulator_checks.json"), encoding="utf-8"))["paired_mc"]["results"]
mc = csv.reset_index(); b0 = mc[mc.variant == "V0_original"].set_index("draw"); md = 0.0
for v in VAR:
    g = mc[mc.variant == v].set_index("draw")
    for k in MCK:
        md = max(md, abs(g[k].median() - sc[v][k]["q50"]), abs((g[k] - b0[k]).median() - sc[v][k]["paired_diff_median"]),
                 abs((g[k] - b0[k]).max() - sc[v][k]["paired_diff_max"]))
    md = max(md, abs(g.string_100.median() / g.central_702.median() - sc[v]["ratio_of_medians_string100_central"]))
check("C: medians, paired differences and ratios in simulator_checks.json equal those recomputed from the CSV", md < 1e-12, f"max |diff| {md:.1e}")
# ---------------------------------------------------------------- (D) combined variant V6 (s18c): same draws, JSON from its CSV
j6 = json.load(open(os.path.join(R, "simulator_checks.json"), encoding="utf-8")).get("combined_V6")
if j6 is None:
    check("D: combined_V6 present in simulator_checks.json", False)
else:
    c6 = pd.read_csv(os.path.join(W, "s18c_paired_mc.csv"))
    b6 = c6[c6.variant == "V0_original"].set_index("draw")[MCK]; g6 = c6[c6.variant == "V6_V1+V2+V3+V4"].set_index("draw")[MCK]
    same = float((b6 - b0[MCK].loc[b6.index]).abs().max().max())
    md6 = max(max(abs(g6[k].median() - j6["paired_mc"][k]["q50"]), abs((g6[k] - b6[k]).median() - j6["paired_mc"][k]["paired_diff_median"])) for k in MCK)
    check("D: V6 baseline equals the s18 V0 draws, and its JSON summary equals that recomputed from s18c_paired_mc.csv",
          same < 1e-9 and md6 < 1e-12 and len(b6) == len(b0), f"baseline |diff| {same:.1e}; summary |diff| {md6:.1e}; n {len(b6)}")
    # V6 applies all four options at once; check the kernel against the definition-level reference for that combination
    o6 = dict(cont_reset=False, requal=True, timebased=True, gap_reset=6)
    lab, Gb, Gt, Gc = CASES[1]
    a6 = sim_core(np.asarray(Gb, float), Gt, Gc, 1, 6, DAY, P, EL, *o6.values()); r6 = reference(Gb, Gt, Gc, 1, 6, DAY, P, TSTEP, **o6)
    check("D: V6 kernel equals the reference simulator (100 kW block, start-up mode, d = 6)", bool(np.array_equal(a6, r6)))
print("verify_s18_variants:", "all checks passed" if not FAIL else f"{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
