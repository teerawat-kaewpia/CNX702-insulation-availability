"""s12 - Architecture-aware insulation-constrained energy availability (revision of s08).

Block conductance (uS) of a DC block of P_b kWp monitored by one insulation monitor:
    G_b(t) = G0_b + G_arr(t) * F(n) * (P_b / P_obs(t))^beta,     G_arr = max(G_leak - G0, 0)
where P_obs is the connected capacity at time t, beta the capacity-scaling exponent, G0_b the
monitor-internal parallel conductance and F(n) an optional growth factor. The block is offline
(availability state A = 0) according to its monitoring mode m:
    m = continuous: offline when G_b > 1000/R_b, back online when G_b < 1000/(h R_b), then d more steps;
    m = start-up  : offline each day until the first daylight step with G_b < 1000/R_b, plus d steps.
For beta = 1 and continuous monitoring this reduces to g_arr(t) > tau_b with
    tau_b = (1000/R_b - G0_b) / P_b   [uS/kWp]   (R_b in kOhm).
Loss L = sum_t P_avail(t) (1 - A(t)) / sum_t P_avail(t). Three available-power baselines:
    b1 daily 95th-percentile ratio P/I (original), b2 daily median ratio, b3 temperature-corrected
    (Faiman cell temperature from ERA5 air temperature and wind, gamma = -0.4 %/K, monthly k per
    capacity level, clipped at the inverter's observed maximum).
Also: event-attributed loss and internal consistency per baseline, one-at-a-time sensitivity,
beta sweep, Monte Carlo uncertainty with month-block bootstrap, conditional growth scenarios,
admissible block size for loss targets, capacity opportunity loss and capacity decisions.
Outputs: results/availability.json, work/tolerance_curve2.csv, work/blocksize_curve.csv, work/mc_draws.csv
"""
from avail_core import *


yrs = [2021, 2022, 2023, 2024]
arch_res = {}
for k, a in ARCH.items():
    off = arch_off(a)
    P_b = a["P"] if "P" in a else a["Pac"] * a["ILR"]
    G0b = G0 if a["G0b"] == "G0" else a["G0b"]
    arch_res[k] = dict(label=a["label"], P_b_kWp=P_b, R_kohm=a["R"], mode="continuous" if a["mode"] == 0 else "start-up",
                       tau_b=(1000.0 / a["R"] - G0b) / P_b, loss_all=loss(off),
                       loss_by_year={y: loss(off, mask=YR == y) for y in yrs})
out["architectures"] = arch_res
print({k: round(v["loss_all"], 2) for k, v in arch_res.items()})

# internal consistency: as-operated plant per baseline
cons = {}
trip_obs = (cls_trip | cls_gate).values
for b in BASE:
    Gb = GLEAK.copy()
    off = sim(Gb, 1000.0 / R_T, 1000.0 / R_C, 0, 0, DAY, PB[b])
    simk = float(np.sum(x["P_" + b].values * off) * 5 / 60)
    dl = (x.I > 20).values                       # daylight steps only (night steps would inflate agreement)
    both = off & trip_obs & dl
    cons[b] = dict(sim_kWh=simk, event_kWh=ev[b]["total_kWh"], ratio=simk / ev[b]["total_kWh"],
                   precision=float(both.sum() / max((off & dl).sum(), 1)), recall=float(both.sum() / max((trip_obs & dl).sum(), 1)),
                   sim_offline_daylight_steps=int((off & dl).sum()), event_daylight_steps=int((trip_obs & dl).sum()))
out["internal_consistency"] = cons

# one-at-a-time sensitivity
KEYS = ["central_702", "central_per_array", "string_100", "string_50", "string_25"]
def run_all(mod=lambda a: a, **kw):
    return {k: loss(arch_off(mod(dict(ARCH[k])), **{kk: vv for kk, vv in kw.items() if kk != "base"}, base=kw.get("base", MAIN)), base=kw.get("base", MAIN)) for k in KEYS}
sens = {"base": run_all()}
for R in [1.16, 1.30, 1.48]:
    sens[f"R_central={R}"] = run_all(lambda a, R=R: {**a, "R": R} if a.get("mode") == 0 and a["R"] < 5 else a)
for G0s in [0.0, 0.5, 1.0, G0]:
    sens[f"G0={G0s:.2f}"] = run_all(G0s=G0s)
for b in BASE:
    sens[f"baseline={b}"] = run_all(base=b)
for dd_ in [0, 1, 3]:
    sens[f"delay_steps={dd_}"] = run_all(lambda a, dd_=dd_: {**a, "d": dd_})
for ilr in [1.0, 1.2, 1.4]:
    sens[f"ILR={ilr}"] = run_all(lambda a, ilr=ilr: {**a, "ILR": ilr} if "ILR" in a else a)
for R in [1000 / 30, R_TL, 50.0, 100.0]:
    sens[f"R_string={R:.1f}"] = run_all(lambda a, R=R: {**a, "R": R} if "ILR" in a else a)
sens["string_mode=continuous"] = run_all(lambda a: {**a, "mode": 0} if "ILR" in a else a)
out["sensitivity_oat"] = sens
# beta sweep
betas = np.round(np.arange(0, 1.51, 0.125), 3)
out["beta_sweep"] = {"beta": betas.tolist(), **{k: [loss(arch_off(ARCH[k], beta=b_)) for b_ in betas] for k in KEYS + ["central_480"]}}
print("beta sweep done")

# Monte Carlo uncertainty (parameters + month-block bootstrap)
NMC = 500; draws = []
MCK = ["central_702", "central_per_array", "string_100", "string_50", "string_25"]
for i in range(NMC):
    beta = rng.uniform(0.5, 1.5); G0s = rng.uniform(0, G0); G0str = rng.uniform(0, G0)
    Rc = rng.uniform(1.16, 1.48); Rs = float(np.exp(rng.uniform(np.log(1000 / 30), np.log(100.0))))
    ilr = rng.uniform(1.1, 1.4); dc = int(rng.integers(0, 2)); ds = int(rng.integers(0, 2)); base = BASE[rng.integers(0, 3)]
    mb = rng.integers(0, len(UM), len(UM)); w = np.bincount(mb, minlength=len(UM)).astype(float)
    row = dict(beta=beta, G0=G0s, G0_string=G0str, R_central=Rc, R_string=Rs, ILR=ilr, d_central=dc, d_string=ds, baseline=base)
    p = PB[base]; wp = p * w[MIDX]
    for k in MCK:
        a = dict(ARCH[k])
        if "ILR" in a: a.update(R=Rs, ILR=ilr, G0b=G0str, d=ds)
        else: a.update(R=Rc, d=dc)
        off = arch_off(a, beta=beta, G0s=G0s, base=base)
        row[k] = float(100 * np.sum(wp * off) / np.sum(wp))
    draws.append(row)
mc = pd.DataFrame(draws); mc.to_csv(os.path.join(W, "mc_draws.csv"), index=False)
out["monte_carlo"] = dict(n=NMC, quantiles={k: {q: float(mc[k].quantile(float(q))) for q in ["0.05", "0.25", "0.5", "0.75", "0.95"]} for k in MCK},
                          P_string100_gt_central702=float((mc.string_100 > mc.central_702).mean()),
                          P_string50_gt_central702=float((mc.string_50 > mc.central_702).mean()),
                          P_string25_gt_central702=float((mc.string_25 > mc.central_702).mean()),
                          P_perarray_lt_central702=float((mc.central_per_array < mc.central_702).mean()),
                          P_perarray_le_0p1=float((mc.central_per_array <= 0.1).mean()))
print(out["monte_carlo"])

# conditional growth scenarios (2024 conditions, growth factor on G_arr)
comp = rob["array_composition"]
r_mid = comp["main"]["pct_per_yr"] / 100; r_hi = comp["main"]["ci"][1] / 100; r_raw = mm["wet_dawn_trend_2020_2024"]["pct_per_yr"] / 100
def F(form, r, n, Fmax=2.0):
    if form == "exponential": return (1 + r) ** n
    if form == "linear": return 1 + r * n
    return 1 + (Fmax - 1) * (1 - np.exp(-r * n / (Fmax - 1)))
m24 = YR == 2024
scen = {}
for form in ["exponential", "linear", "saturating"]:
    for lab, r in [("r0", 0.0), ("r_mid", r_mid), ("r_hi", r_hi), ("r_raw", r_raw)]:
        if form != "exponential" and lab == "r0": continue
        for k in ["central_702", "central_per_array", "string_100", "string_25"]:
            scen.setdefault(f"{form}|{lab}", {})[k] = {2024 + n: loss(arch_off(ARCH[k], F=F(form, r, n)), mask=m24) for n in [0, 2, 4, 6, 8, 10]}
out["scenarios"] = dict(rates=dict(r_mid=r_mid, r_hi=r_hi, r_raw=r_raw), saturating_Fmax=2.0, table=scen)

# admissible block size (beta = 1) for loss targets
DES = {"low_R_continuous": dict(R=R_T, mode=0, G0b="G0", d=0), "TL_startup": dict(R=R_TL, mode=1, G0b=0.0, d=1),
       "TL_continuous": dict(R=R_TL, mode=0, G0b=0.0, d=1)}
def loss_P(des, P, Fv, mask=m24):
    return loss(arch_off({**des, "P": P}, F=Fv), mask=mask)
adm = {}
for dn, des in DES.items():
    for clab, Fv in [("2024", 1.0), ("2030_r_mid", F("exponential", r_mid, 6)), ("2030_r_hi", F("exponential", r_hi, 6))]:
        for tgt in [0.5, 1.0, 2.0]:
            lo, hi = 1.0, 20000.0
            if loss_P(des, lo, Fv) > tgt: adm[f"{dn}|{clab}|{tgt}"] = 0.0; continue
            for _ in range(28):
                mid_ = np.sqrt(lo * hi)
                if loss_P(des, mid_, Fv) <= tgt: lo = mid_
                else: hi = mid_
            adm[f"{dn}|{clab}|{tgt}"] = float(lo)
out["admissible_block_kWp"] = adm
Pg = np.geomspace(5, 3000, 45); rows = []
for dn, des in DES.items():
    for clab, Fv in [("2024", 1.0), ("2030_r_mid", F("exponential", r_mid, 6))]:
        for P in Pg: rows.append(dict(design=dn, cond=clab, P=P, loss=loss_P(des, P, Fv)))
pd.DataFrame(rows).to_csv(os.path.join(W, "blocksize_curve.csv"), index=False)

# tolerance curve with array conductance only (beta = 1): L(tau) by year, both modes
garr = np.maximum(GLEAK - G0, 0) / KWP; rows = []
for tau in np.geomspace(0.05, 20, 60):
    oc = sim(garr, tau, tau / HYST, 0, 0, DAY, PB[MAIN]); os_ = sim(garr, tau, tau, 1, 0, DAY, PB[MAIN])
    for y in yrs + ["all"]:
        m = np.ones(len(x), bool) if y == "all" else (YR == y)
        rows.append(dict(tau=tau, year=y, loss_cont=loss(oc, mask=m), loss_start=loss(os_, mask=m)))
pd.DataFrame(rows).to_csv(os.path.join(W, "tolerance_curve2.csv"), index=False)

# capacity opportunity loss vs insulation loss (2021-2024, all baselines)
opp = {}
for b in BASE:
    pk = x["P_" + b].values / KWP
    E_opp = float(np.sum(pk * (702.0 - KWP)) * 5 / 60); E_full = float(np.sum(pk * 702.0) * 5 / 60)
    opp[b] = dict(E_opportunity_MWh=E_opp / 1000, E_full_plant_MWh=E_full / 1000, opp_share_of_full_pct=100 * E_opp / E_full,
                  insulation_event_MWh=ev[b]["total_kWh"] / 1000, ratio_opp_to_insulation=E_opp / ev[b]["total_kWh"])
out["capacity_opportunity"] = opp

# capacity decision: delivered energy vs connected capacity, and concentrated-leakage break-even
dec = {}
for beta in [0.5, 1.0, 1.5]:
    for clab, Fv in [("2024", 1.0), ("2030_r_mid", F("exponential", r_mid, 6)), ("2030_r_hi", F("exponential", r_hi, 6))]:
        dec[f"beta={beta}|{clab}"] = {int(P): (P / 702) * (1 - loss(arch_off({**ARCH["central_702"], "P": float(P)}, beta=beta, F=Fv), mask=m24) / 100)
                                      for P in range(78, 703, 78)}
out["capacity_decision"] = dec
# concentrated: share phi of the 702-kWp array conductance sits in one 78-kWp array; disconnecting it leaves (1-phi)
be = {}
for clab, Fv in [("2024", 1.0), ("2030_r_mid", F("exponential", r_mid, 6)), ("2030_r_hi", F("exponential", r_hi, 6))]:
    Ga702 = np.maximum(GLEAK - G0, 0) * (702.0 / KWP) * Fv
    off702 = sim(G0 + Ga702, 1000 / R_T, 1000 / R_C, 0, 0, DAY, PB[MAIN]); D702 = 1 - loss(off702, mask=m24) / 100
    res = []
    for phi in np.round(np.arange(0, 1.001, 0.05), 2):
        off624 = sim(G0 + (1 - phi) * Ga702, 1000 / R_T, 1000 / R_C, 0, 0, DAY, PB[MAIN])
        res.append(dict(phi=float(phi), D624=(624 / 702) * (1 - loss(off624, mask=m24) / 100)))
    phis = [r["phi"] for r in res if r["D624"] > D702]
    be[clab] = dict(D702=D702, curve=res, breakeven_phi=(min(phis) if phis else None))
out["concentrated_leak_breakeven"] = be
save_json(out, "availability.json")
print({k: v for k, v in out.items() if k in ("internal_consistency", "event_attributed_loss", "admissible_block_kWp", "capacity_opportunity")})
print({k: v["breakeven_phi"] for k, v in be.items()})
