"""s10b - Figures 8-11 of the revised manuscript (architecture-aware availability framework).
Same style as s10 (panel letters only, no panel titles)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.labelsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False, "legend.fontsize": 7,
                     "lines.linewidth": 1.5, "savefig.dpi": 600})
def letter(ax, s): ax.text(-0.14, 1.04, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK, va="bottom")
def save(fig, name):
    fig.savefig(os.path.join(F, name + ".png"), bbox_inches="tight"); fig.savefig(os.path.join(F, name + ".pdf"), bbox_inches="tight"); plt.close(fig)
av = load_json("availability.json"); fc = load_json("forecast.json"); rob = load_json("robustness.json")
A = av["architectures"]
LAB = {"central_702": "central 702 kWp", "central_480": "central 480 kWp", "central_per_array": "per-array monitor 78 kWp",
       "string_100": "TL string 100 kW", "string_50": "TL string 50 kW", "string_25": "TL string 25 kW"}
COL = {"central_702": C[0], "central_480": C[2], "central_per_array": C[5], "string_100": C[1], "string_50": C[3], "string_25": C[4]}

# ---------- Fig 8: (a) energy-weighted exceedance curve by year (bootstrap bands) and dynamic simulator, (b) loss vs block size per monitor design,
#                 (c) ranking-reversal map: string-block loss relative to the central inverter against block size (fifteenth review)
ec = pd.read_csv(os.path.join(W, "exceedance_curve.csv"))
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.75), gridspec_kw=dict(wspace=0.42))
for yr, cc in zip(["2021", "2022", "2023", "2024"], C[:4]):
    s_ = ec[ec.subset == yr]
    ax[0].fill_between(s_.tau, s_.lo.clip(lower=0.003), s_.hi.clip(lower=0.003), color=cc, alpha=0.18, linewidth=0)
    ax[0].plot(s_.tau, s_.L0.clip(lower=0.003), color=cc, label=yr)
for sub, lab, ls in [("dynamic_continuous_d1", "simulated, continuous", "--"), ("dynamic_startup_d1", "simulated, start-up", ":")]:
    s_ = ec[ec.subset == sub]; ax[0].plot(s_.tau, s_.L0.clip(lower=0.003), ls, color=INK2, lw=1, label=lab)
for k_ in ["central_702", "string_100", "string_25"]:
    a = A[k_]; ax[0].plot(a["tau_b"], max(a["loss_all"], 0.003), "o", color=INK, ms=3.5, zorder=4)
ax[0].axhline(1.0, color=INK2, lw=0.6, ls=":")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_ylim(0.003, 60); ax[0].set_xlim(0.1, 10)
ax[0].set_xlabel("Block tolerance τ$_b$ ($\\mu$S kWp$^{-1}$)"); ax[0].set_ylabel("Energy share L$_0$ or loss (%)")
ax[0].legend(fontsize=5.2, loc="lower left"); letter(ax[0], "a")
bc = pd.read_csv(os.path.join(W, "blocksize_curve.csv"))
for (dn, lab), cc in zip([("low_R_continuous", "1.16 kΩ, continuous"), ("TL_continuous", "36.7 kΩ, continuous"),
                          ("TL_startup", "36.7 kΩ, start-up check")], [C[0], C[6], C[1]]):
    for cond, ls in [("2024", "-"), ("2030_r_mid", "--")]:
        s_ = bc[(bc.design == dn) & (bc.cond == cond)]
        ax[1].plot(s_.P, s_.loss.clip(lower=0.003), ls, color=cc, label=lab if cond == "2024" else None)
ax[1].plot([], [], "-", color=INK2, label="2024 leakage"); ax[1].plot([], [], "--", color=INK2, label="2030, +%.0f %%/yr" % (100 * av["scenarios"]["rates"]["r_mid"]))
ax[1].axhline(1.0, color=INK2, lw=0.8, ls=":")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_ylim(0.003, 60)
ax[1].set_xlabel("DC block per monitor P$_b$ (kWp)"); ax[1].set_ylabel("Insulation-gated energy loss (%)")
ax[1].legend(fontsize=5.2, loc="lower right"); letter(ax[1], "b")
rm = pd.read_csv(os.path.join(W, "regime_map.csv")); rg_ = load_json("regime.json")["regime_map"]; Lc = rg_["central_loss_pct"]; tc_ = rg_["tau_central"]
sel = rm[(rm["mode"] == "start-up") & (rm.delay_steps == 1) & (np.isclose(rm.R_kohm, rm.R_kohm.min()))]
for (conc, lab), cc in zip([("uniform", "uniform"), ("alpha=1", "α = 1"), ("alpha=0.1", "α = 0.1"), ("single_array", "one array")], [C[0], C[2], C[3], C[7]]):
    g_ = sel[sel.conc == conc].groupby("P_kWp").L_string.median()
    ax[2].plot(g_.index, (g_ / Lc).clip(lower=0.01), "o-", ms=2.5, color=cc, label=lab)
g_ = rm[(rm["mode"] == "continuous") & (rm.delay_steps == 1) & (rm.conc == "uniform") & np.isclose(rm.R_kohm, rm.R_kohm.min())].groupby("P_kWp").L_string.median()
ax[2].plot(g_.index, (g_ / Lc).clip(lower=0.01), "--", color=C[0], lw=1, label="uniform, continuous")
ax[2].axhline(1.0, color=INK, lw=0.8)
ax[2].text(145, 1.15, "string loses more", ha="right", fontsize=5.6, color=INK2, va="bottom"); ax[2].text(145, 0.87, "string loses less", ha="right", fontsize=5.6, color=INK2, va="top")
ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_ylim(0.01, 30)
ax[2].set_xlabel("String block, 36.7 kΩ (kWp)"); ax[2].set_ylabel("Loss relative to central inverter")
k_ = 1000.0 / (rm.R_kohm.min() * tc_)
ax[2].set_xlim(4.5, 150)
sec = ax[2].twiny(); sec.set_xscale("log"); sec.set_xlim(ax[2].get_xlim()); sec.grid(False)
rr_ = [0.25, 0.5, 1, 2, 4]; sec.set_xticks([k_ / r for r in rr_]); sec.set_xticklabels([f"{r:g}" for r in rr_], fontsize=6); sec.minorticks_off()
sec.spines["top"].set_visible(True); sec.set_xlabel("τ$_{string}$/τ$_{central}$", fontsize=6.5)
ax[2].legend(fontsize=5.2, loc="lower right"); letter(ax[2], "c")
save(fig, "Fig8_tolerance_law")

# ---------- Fig 9: (a) capacity decision, (b) ROC with the two fixed rules
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
cd = av["capacity_decision"]
for (cond, lab), cc in zip([("2024", "2024 leakage"), ("2030_r_mid", "2030, central growth"), ("2030_r_hi", "2030, upper growth")], [C[0], C[1], C[7]]):
    P = [int(p) for p in cd[f"beta=1.0|{cond}"]]
    y1 = [100 * cd[f"beta=1.0|{cond}"][str(p)] for p in P]
    lo = [100 * min(cd[f"beta={b}|{cond}"][str(p)] for b in ("0.5", "1.0", "1.5")) for p in P]
    hi = [100 * max(cd[f"beta={b}|{cond}"][str(p)] for b in ("0.5", "1.0", "1.5")) for p in P]
    ax[0].fill_between(P, lo, hi, color=cc, alpha=0.18, linewidth=0)
    ax[0].plot(P, y1, "o-", color=cc, ms=3.5, label=lab)
ax[0].plot([0, 702], [0, 100], color=INK2, ls=":", lw=0.8, label="no insulation loss")
ax[0].set_xlabel("Connected DC capacity (kWp)"); ax[0].set_ylabel("Delivered energy (% of lossless 702 kWp)"); ax[0].legend(fontsize=6.5); letter(ax[0], "a")
fr = pd.read_csv(os.path.join(W, "forecast_rolling.csv"))
from sklearn.metrics import roc_curve
ro = fc["rolling_origin"]
for k_, lab, cc in [("riso_only", "evening $R_{iso}$", C[0]), ("full", "evening $R_{iso}$ + weather", C[2]), ("climatology", "monthly climatology", C[1])]:
    s_ = fr[fr.model == k_]; f_, t_, _ = roc_curve(s_.y, s_.p); ax[1].plot(f_, t_, color=cc, label=f"{lab} (AUC {ro[k_]['auc']:.2f})")
wp = rob["warning_as_predictor"]; rr = fc["rule_evening_riso"]
ax[1].plot(wp["false_alarm_rate"], wp["recall"], "D", color=C[3], ms=5, label="45 kΩ warning active at 19–21 h")
ax[1].plot(rr["false_alarm_rate"], rr["recall"], "^", color=C[6], ms=5, label=f"evening $R_{{iso}}$ < {rr['cut_kohm']:.0f} kΩ (all-data cut)")
r2_ = load_json("review2.json")["early_warning"]["rolling_cut"]
ax[1].plot(r2_["false_alarm_rate"], r2_["recall"], "v", color=C[7], ms=5, label="evening $R_{iso}$ cut re-selected monthly")
ax[1].plot([0, 1], [0, 1], color=INK2, ls=":", lw=0.8); ax[1].set_xlabel("False-alarm rate"); ax[1].set_ylabel("Hit rate")
ax[1].legend(fontsize=6.0, loc="lower right"); letter(ax[1], "b")
save(fig, "Fig11_decisions")

# ---------- Fig 10: (a) beta sweep, (b) Monte Carlo distributions
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1, 1], wspace=0.42))
bs = av["beta_sweep"]
for k_ in ["central_702", "central_480", "string_100", "string_50", "string_25"]:
    ax[0].plot(bs["beta"], np.maximum(bs[k_], 0.003), "o-", ms=3, color=COL[k_], label=LAB[k_])
ax[0].axvline(1.0, color=INK2, lw=0.8, ls=":")
ax[0].set_yscale("log"); ax[0].set_ylim(0.003, 60); ax[0].set_xlabel("Capacity-scaling exponent β"); ax[0].set_ylabel("Insulation-gated energy loss (%)")
ax[0].legend(fontsize=5.6, loc="lower left", ncol=1); letter(ax[0], "a")
keys = ["central_702", "central_per_array", "string_25", "string_50", "string_100"]
SHORT = {"central_702": "central\n702", "central_per_array": "per-\narray", "string_25": "TL\n25 kW", "string_50": "TL\n50 kW", "string_100": "TL\n100 kW"}
for j, (fn, lt) in enumerate([("mc2_draws.csv", "b"), ("mc_cons_draws.csv", "c")], start=1):
    mc = pd.read_csv(os.path.join(W, fn))
    data = [np.maximum(mc[k].values, 0.003) for k in keys]
    bp = ax[j].boxplot(data, whis=(5, 95), widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1))
    for p_, k_ in zip(bp["boxes"], keys): p_.set_facecolor(COL[k_]); p_.set_alpha(0.55); p_.set_edgecolor(COL[k_])
    ax[j].set_yscale("log"); ax[j].set_ylim(0.002, 60)
    ax[j].set_xticks(range(1, len(keys) + 1)); ax[j].set_xticklabels([SHORT[k] for k in keys], fontsize=6.3)
    ax[j].set_ylabel("Insulation-gated energy loss (%)"); letter(ax[j], lt)
save(fig, "Fig9_uncertainty")

# ---------- Fig 11: conditional growth scenarios
tb = av["scenarios"]["table"]; rates = av["scenarios"]["rates"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
SC = [("exponential|r0", "no growth", INK2, ":"), ("saturating|r_mid", "saturating, central rate", C[2], "-"), ("linear|r_mid", "linear, central rate", C[3], "-"),
      ("exponential|r_mid", f"exponential, +{100*rates['r_mid']:.0f} %/yr", C[0], "-"), ("exponential|r_hi", f"exponential, +{100*rates['r_hi']:.0f} %/yr", C[7], "--")]
for i, k_ in enumerate(["central_702", "string_100"]):
    for sk, lab, cc, ls in SC:
        yv = tb[sk][k_]; ax[i].plot([int(y) for y in yv], list(yv.values()), ls, color=cc, marker="o", ms=2.5, label=lab)
    ax[i].set_xlabel("Year (conditional scenarios from the 2024 record)"); letter(ax[i], "ab"[i])
    ax[i].text(0.02, 0.97, LAB[k_], transform=ax[i].transAxes, fontsize=7, va="top", color=INK)
ax[0].set_ylabel("Insulation-gated energy loss (%)"); ax[0].legend(fontsize=6.0, loc="center left")
save(fig, "Fig10_scenarios")
print("framework figures written")
