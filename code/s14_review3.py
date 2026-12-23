"""s14 - Analyses added for the third internal review.

(A) DC grounding evidence from the inverter records: state of the ground-fault-detector input (DInGfdi) and insulation-monitor
    switch channels (IsoSmidSwI) in the 5-min CSV export, and the PV+/PV- to earth voltages of 2024 (a functionally grounded pole would
    sit near 0 V to earth).
(B) Energy accounting by calendar year including 17-31 December 2020 (the loss analyses start on 17 December 2020).
(C) Full-plant extrapolation sensitivity of the conserving model: G_tot = G_arr * (702/P_obs)**beta_ext, beta_ext = 0.5, 1, 1.5,
    with uniform, alpha = 1, alpha = 0.1 and single-array allocations.
(D) Architecture comparison restricted to 2023-2024, the years in which the switching model agrees well with recorded events.
Output: results/review3.json
"""
import glob, io, collections, time
import numpy as np, pandas as pd
from cons_core import *

R3 = {}
# ------------------------------------------------------------------ (A) grounding evidence
RAW = data_path("CNX702_RAW")
fs = sorted(glob.glob(os.path.join(RAW, "702 kWp Solar Farm", "20*", "*.csv")))
cnt = {c: collections.Counter() for c in ["DInGfdi", "IsoSmidSwI", "Type"]}; yrs_with = collections.Counter(); nfile = 0
for f in fs:
    try:
        L = open(f, encoding="latin-1").read().splitlines()
        hi = next(i for i, l in enumerate(L) if l.startswith("TimeStamp"))
        df = pd.read_csv(io.StringIO("\n".join([L[hi]] + L[hi + 2:])), sep=";", dtype=str, on_bad_lines="skip")
    except Exception:
        continue
    nfile += 1
    if "DInGfdi" in df: yrs_with[os.path.basename(os.path.dirname(f))[:4]] += len(df)
    for c in cnt:
        if c in df: cnt[c].update(v.split(":")[-1] if ":" in v else v for v in df[c].dropna())
g1 = pd.read_csv(os.path.join(W, "inv1c_2024.csv.gz"), usecols=["VposPE", "VnegPE", "Vpv", "Pac"])
g1 = g1[(g1.Pac > 5) & (g1.Vpv > 300)].dropna()
s_ = -g1.VnegPE / (g1.VposPE - g1.VnegPE)
R3["grounding"] = dict(n_csv_files=nfile, records_with_gfdi_channel_by_year=dict(yrs_with),
                       DInGfdi_values={k: int(v) for k, v in cnt["DInGfdi"].items()}, IsoSmidSwI_values={k: int(v) for k, v in cnt["IsoSmidSwI"].items()},
                       n_operating_minutes_2024=int(len(g1)), share_min_abs_pole_to_earth_lt_20V=float(((g1.VnegPE.abs() < 20) | (g1.VposPE.abs() < 20)).mean()),
                       share_min_abs_pole_to_earth_lt_5pct_Vpv=float(((g1.VnegPE.abs() < 0.05 * g1.Vpv) | (g1.VposPE.abs() < 0.05 * g1.Vpv)).mean()),
                       s_star_quantiles={str(q): float(s_.quantile(q)) for q in [0.001, 0.01, 0.5, 0.99, 0.999]},
                       VnegPE_median=float(g1.VnegPE.median()), VposPE_median=float(g1.VposPE.median()))
print("grounding", R3["grounding"])

# ------------------------------------------------------------------ (B) energy accounting incl. December 2020
sh = (x["P_" + MAIN] - x.Pac).clip(lower=0) * 5 / 60
acct = {}
for y in range(2020, 2025):
    m = (x.yr == y).values
    acct[str(y)] = dict(days=int(x.day[m].nunique()), E_MWh=float(x.Pac[m].sum() * 5 / 60 / 1000), trip_kWh=float(sh[cls_trip & m].sum()),
                        gate_kWh=float(sh[cls_gate & m].sum()),
                        pct_by_baseline={b: float(100 * ((x["P_" + b] - x.Pac).clip(lower=0) * 5 / 60)[(cls_trip | cls_gate) & m].sum() / (x.Pac[m].sum() * 5 / 60)) for b in BASE},
                        time_tripped_pct=float(100 * (x.ErrNo[m] == 3501).mean()), first_day=str(x.day[m].min().date()))
tot = dict(days=int(x.day.nunique()), E_MWh=float(x.Pac.sum() * 5 / 60 / 1000), trip_kWh=float(sh[cls_trip].sum()), gate_kWh=float(sh[cls_gate].sum()))
m21 = (x.yr >= 2021).values
tot_21_24 = dict(days=int(x.day[m21].nunique()), E_MWh=float(x.Pac[m21].sum() * 5 / 60 / 1000),
                 loss_pct_main=float(100 * sh[(cls_trip | cls_gate) & m21].sum() / (x.Pac[m21].sum() * 5 / 60)))
R3["energy_by_year"] = dict(years=acct, total_17Dec2020_2024=tot, total_2021_2024_only=tot_21_24,
                            loss_pct_main_full=float(100 * sh[cls_trip | cls_gate].sum() / (x.Pac.sum() * 5 / 60)))
print("acct", tot, tot_21_24)

# ------------------------------------------------------------------ (C) full-plant extrapolation exponent
ARCHS = ["central_702", "central_480", "central_per_array", "string_100", "string_50", "string_25", "string_100_cont", "residential_5"]
rgx = np.random.default_rng(1401)
WSETS = {"uniform": [weights("uniform")], "alpha=1": [weights("dirichlet", 1.0, rgx) for _ in range(20)],
         "alpha=0.1": [weights("dirichlet", 0.1, rgx) for _ in range(20)], "single_array": [weights("single_array")]}
OFFS = {k: [int(rgx.integers(0, CA[k]["k"])) for _ in range(20)] for k in ARCHS}
ext = {}; t0 = time.time()
for be in [0.5, 1.0, 1.5]:
    ctx = make_ctx(bext=be); ext[str(be)] = {}
    for wl, ws in WSETS.items():
        vals = {k: float(np.median([ca_loss(k, w, OFFS[k][j % 20], ctx=ctx) for j, w in enumerate(ws)])) for k in ARCHS}
        vals["ranking_central_below_commercial_strings"] = bool(all(vals[s] > vals["central_702"] for s in ["string_100", "string_50", "string_25"]))
        ext[str(be)][wl] = vals
    print("bext", be, {wl: round(v["string_100"], 2) for wl, v in ext[str(be)].items()}, round(time.time() - t0))
R3["extrapolation_exponent"] = ext

# ------------------------------------------------------------------ (D) 2023-2024 only
m34 = (YR >= 2023)
beta_model = {k: loss(arch_off(ARCH[k]), mask=m34) for k in ARCHS}
ctx34 = make_ctx(m34)
cons34 = {}
for wl, ws in WSETS.items():
    cons34[wl] = {k: float(np.median([ca_loss(k, w, OFFS[k][j % 20], ctx=ctx34) for j, w in enumerate(ws)])) for k in ARCHS}
R3["years_2023_2024"] = dict(beta1_model=beta_model, conserving=cons34,
                             ranking_holds=bool(all(cons34[wl][s] > cons34[wl]["central_702"] for wl in cons34 for s in ["string_100", "string_50", "string_25"])),
                             event_loss_pct_main=float(100 * sh[(cls_trip | cls_gate) & (x.yr >= 2023).values].sum() / (x.Pac[(x.yr >= 2023).values].sum() * 5 / 60)),
                             sim_over_event_ratio=float(np.sum((PB[MAIN] * KWP * 5 / 60)[m34 & sim(GLEAK, 1000.0 / R_T, 1000.0 / R_C, 0, 0, DAY, PB[MAIN])]) /
                                                        sh[(cls_trip | cls_gate) & (x.yr >= 2023).values].sum()))
print("2023-24", R3["years_2023_2024"]["ranking_holds"], {k: round(v, 2) for k, v in beta_model.items()})
save_json(R3, "review3.json")
