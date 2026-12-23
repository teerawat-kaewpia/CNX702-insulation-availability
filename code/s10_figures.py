"""s10 - Manuscript figures (600 dpi PNG + PDF). Panel letters only, no panel titles."""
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

thr = load_json("thresholds.json"); cond = load_json("conductance.json"); mm = load_json("moisture_memory.json")
loc = load_json("locator.json"); fc = load_json("forecast.json")
av = load_json("availability.json"); rob = load_json("robustness.json")
d = attach_capacity(load_inv5()); cap = load_capacity()
R_W, R_WC, R_T, R_TC = thr["R_warn_kohm"], thr["R_warn_clear_kohm"], thr["trip_3501_1min"]["riso_onset_minute_median"], thr["trip_3501_1min"]["riso_clear_minute_median"]

# ---------- Fig 1: record overview
fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.6]})
c2 = cap.dropna(subset=["kWp_log"])
ax[0].step(c2.month, c2.kWp_log, where="post", color=C[0])
ax[0].fill_between(c2.month, 0, c2.kWp_log, step="post", color=C[0], alpha=0.15, linewidth=0)
days = d.t.dt.normalize().unique()
ax[0].plot(days, np.full(len(days), -60), "|", color=INK2, ms=4, mew=0.4)
ax[0].set_ylabel("Connected DC capacity (kWp)"); ax[0].set_ylim(-110, 760); ax[0].set_yticks([0, 156, 312, 468, 624, 702])
ax[0].text(days[0] - pd.Timedelta("20D"), -60, "logged days", fontsize=6.5, color=INK2, va="center", ha="right")
letter(ax[0], "a")
dd = d[d.Riso.between(0.1, 1000)].set_index("t").Riso
dm = dd.resample("D").agg(["min", "median", "max"])
ax[1].fill_between(dm.index, dm["min"], dm["max"], color=C[0], alpha=0.18, linewidth=0, label="daily range")
ax[1].plot(dm.index, dm["median"], ".", ms=1.2, color=C[0], label="daily median")
for y, lab, col in [(R_W, f"warning on {R_W:.0f} k$\\Omega$", C[3]), (R_T, f"trip {R_T:.2f} k$\\Omega$", C[7])]:
    ax[1].axhline(y, color=col, lw=1, ls="--"); ax[1].text(pd.Timestamp("2017-02-01"), y * 1.12, lab, ha="left", fontsize=6.5, color=INK)
ax[1].set_yscale("log"); ax[1].set_ylabel("Insulation resistance $R_{iso}$ (k$\\Omega$)"); ax[1].set_ylim(0.3, 3000)
ax[1].legend(loc="upper left", ncol=2); letter(ax[1], "b")
save(fig, "Fig1_record")

# ---------- Fig 2: threshold identification
l1 = pd.read_csv(os.path.join(W, "inv1c_2024.csv.gz"), parse_dates=["t"]).drop_duplicates("t").sort_values("t")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
pc = pd.DataFrame(thr["prob_curve"])
mid = [np.sqrt(float(s.strip("(]").split(",")[0]) * float(s.strip("(]").split(",")[1])) if float(s.strip("(]").split(",")[0]) > 0 else 0.5 for s in pc.rb]
mid = np.minimum(mid, 3000)
ax[0].plot(mid, pc.p3601, "o-", color=C[3], ms=4, label="warning (event 3601)")
ax[0].plot(mid, pc.p3501, "s-", color=C[7], ms=4, label="trip (event 3501)")
ax[0].set_xscale("log"); ax[0].set_xlabel("$R_{iso}$ (k$\\Omega$)"); ax[0].set_ylabel("Share of records with event active"); ax[0].legend(loc="center right")
letter(ax[0], "a")
s = l1[l1.t >= "2024-01-01"].reset_index(drop=True)   # same event definition as s04 (continuous 1-min steps only)
cont = s.t.diff() <= pd.Timedelta("1min") * 1.2
on = s[(s.ErrNo == 3601) & (s.ErrNo.shift(1) == 0) & cont].Riso; off = s[(s.ErrNo == 0) & (s.ErrNo.shift(1) == 3601) & cont].Riso
ton = s[(s.ErrNo == 3501) & (s.ErrNo.shift(1) != 3501) & cont].Riso; toff = s[(s.ErrNo != 3501) & (s.ErrNo.shift(1) == 3501) & cont].Riso
bins = np.geomspace(0.5, 100, 80)
for v, lab, col in [(ton, "trip onset", C[7]), (toff, "trip cleared", C[1]), (on, "warning onset", C[3]), (off, "warning cleared", C[2])]:
    ax[1].hist(v, bins=bins, histtype="step", lw=1.5, color=col, label=f"{lab} (n={len(v)})")
ax[1].set_xscale("log"); ax[1].set_xlabel("$R_{iso}$ in the transition minute (k$\\Omega$)"); ax[1].set_ylabel("Transitions (2024, 1-min)")
ax[1].legend(loc="upper center", fontsize=6.5); letter(ax[1], "b")
save(fig, "Fig2_thresholds")

# ---------- Fig 3: diurnal-seasonal specific conductance heatmap (2021-2024)
h = pd.read_csv(os.path.join(W, "hourly_g.csv"), parse_dates=["t"], index_col="t")
pv = h.pivot_table(index="moy", columns="hr", values="g", aggfunc="median")
fig, ax = plt.subplots(figsize=(7.2, 2.9))
im = ax.imshow(np.log10(pv.values), aspect="auto", cmap="Blues", origin="lower", extent=[-0.5, 23.5, 0.5, 12.5])
ax.set_xticks(range(0, 24, 3)); ax.set_yticks(range(1, 13)); ax.set_yticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
ax.set_xlabel("Hour of day (UTC+7)"); ax.set_ylabel("Month"); ax.grid(False)
cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("log$_{10}$ specific conductance $g$ ($\\mu$S kWp$^{-1}$)")
tau_c = av["architectures"]["central_702"]["tau_b"]
cs = ax.contour(np.arange(24), np.arange(1, 13), np.log10(pv.values), levels=[np.log10(tau_c / 5), np.log10(tau_c)], colors=[INK2, INK], linewidths=[0.8, 1.2])
ax.clabel(cs, fmt={np.log10(tau_c / 5): "τ$_b$/5", np.log10(tau_c): "τ$_b$ (702 kWp)"}, fontsize=6.5)
save(fig, "Fig3_diurnal_seasonal")

# ---------- Fig 4: moisture
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
hh = h.copy(); e = load_era5()
hh["RH12"] = e.RH.clip(upper=100).ewm(alpha=1 - np.exp(-1 / 12), adjust=False).mean().reindex(hh.index)
b = pd.cut(hh.RH12, np.arange(40, 101, 5)); grp = hh.groupby(b, observed=True).g
q = grp.quantile([.25, .5, .75]).unstack(); xm = [iv.mid for iv in q.index]
for yr, col in zip([2021, 2022, 2023, 2024], C[:4]):
    gy = hh[hh.yr == yr].groupby(pd.cut(hh[hh.yr == yr].RH12, np.arange(40, 101, 5)), observed=True).g.median()
    ax[0].plot([iv.mid for iv in gy.index], gy.values, "-", color=col, lw=1.2, label=str(yr))
ax[0].axhline(tau_c, color=INK, ls="--", lw=1); ax[0].text(42, tau_c * 1.2, "τ$_b$ of the 702 kWp central inverter", fontsize=6.5)
ax[0].set_yscale("log"); ax[0].set_xlabel("12-h mean relative humidity, ERA5 (%)"); ax[0].set_ylabel("Median $g$ ($\\mu$S kWp$^{-1}$)"); ax[0].legend(title="year", ncol=2)
letter(ax[0], "a")
pf = pd.DataFrame(mm["profile"])
ax[1].plot(pf.tau_h, pf.r2, "o-", color=C[0], ms=4, label="in-sample")
ax[1].plot(pf.tau_h, pf.loyo_r2_mean, "s-", color=C[1], ms=4, label="leave-one-year-out")
ax[1].set_xscale("log"); ax[1].set_xlabel("Humidity memory time constant $t_m$ (h)"); ax[1].set_ylabel("$R^2$ of log $g$"); ax[1].legend()
ax[1].axvline(mm["best_single_tau_h"], color=INK2, lw=0.8, ls=":"); letter(ax[1], "b")
save(fig, "Fig4_moisture")

# ---------- Fig 5: activation trend
dg = pd.read_csv(os.path.join(W, "daily_g.csv"), parse_dates=["day"], index_col="day")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
yrs = list(range(2018, 2025))
for k_, (col, months, lab, cc) in enumerate([("g_dawn", [7, 8, 9], "wet season (Jul-Sep), dawn peak", C[0]), ("g_aft", [1, 2, 3], "dry season (Jan-Mar), afternoon", C[1])]):
    data = [dg[dg.good & dg.moy.isin(months) & (dg.yr == y)][col].dropna().values for y in yrs]
    pos = np.array(yrs) + (k_ - 0.5) * 0.35
    bp = ax[0].boxplot([v if len(v) else [np.nan] for v in data], positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                       medianprops=dict(color=INK, lw=1), whiskerprops=dict(color=cc), capprops=dict(color=cc))
    for p_ in bp["boxes"]: p_.set_facecolor(cc); p_.set_alpha(0.5); p_.set_edgecolor(cc)
    ax[0].plot([], [], "s", color=cc, alpha=0.6, label=lab)
ax[0].axhline(tau_c, color=INK, ls="--", lw=1, label="τ$_b$ of the 702 kWp central inverter")
kw_wet = {y: dg[dg.good & dg.moy.isin([7, 8, 9]) & (dg.yr == y)].kWp.median() for y in yrs}
ax[0].set_yscale("log"); ax[0].set_ylim(1.5e-3, 12); ax[0].set_xticks(yrs)
ax[0].set_xticklabels([f"{y}\n{kw_wet[y]:.0f}" if np.isfinite(kw_wet[y]) else f"{y}\n–" for y in yrs], fontsize=6.5)
ax[0].text(1.0, -0.15, "kWp (Jul–Sep)", transform=ax[0].transAxes, fontsize=6, color=INK2, ha="right", va="top"); ax[0].set_ylabel("$g$ ($\\mu$S kWp$^{-1}$)"); ax[0].legend(loc="upper left", fontsize=6.3)
letter(ax[0], "a")
sw = thr["share_time_warning_by_year"]; st_ = thr["share_time_trip_by_year"]
yy = [int(k) for k in sw]
ax[1].bar(np.array(yy) - 0.2, [100 * sw[str(k)] if str(k) in sw else 100 * sw[k] for k in yy], 0.38, color=C[3], label="warning active")
ax[1].bar(np.array(yy) + 0.2, [100 * st_[str(k)] if str(k) in st_ else 100 * st_[k] for k in yy], 0.38, color=C[7], label="tripped")
ax[1].set_yscale("symlog", linthresh=0.1); ax[1].set_ylabel("Share of logged time (%)"); ax[1].set_xticks(yy); ax[1].legend(loc="upper left")
letter(ax[1], "b")
save(fig, "Fig5_activation")

# ---------- Fig 6: capacity natural experiments
st = pd.DataFrame(cond["A2_steps"])
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for col, lab, cc, mk in [("G_aft", "afternoon (dry, warm)", C[1], "o"), ("G_pre", "pre-dawn (moist)", C[0], "s")]:
    s_ = st[st.col == col]
    ax.scatter(s_.cap_ratio, s_.G_ratio, color=cc, marker=mk, s=28, edgecolor="white", linewidth=0.8, label=lab, zorder=3)
xx = np.geomspace(0.2, 8, 10); ax.plot(xx, xx, color=INK, lw=1, ls="--", label="proportional ($\\beta$=1)")
ax.plot(xx, np.ones_like(xx), color=INK2, lw=0.8, ls=":", label="no scaling ($\\beta$=0)")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Capacity ratio after/before"); ax.set_ylabel("Conductance ratio after/before")
ax.set_xticks([0.25, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"]); ax.minorticks_off()
ax.legend(fontsize=6.5, loc="lower right")
save(fig, "Fig6_capacity_steps")

# ---------- Fig 7: locator
lb = pd.DataFrame(loc["bins"])
fig, ax = plt.subplots(figsize=(3.5, 3.0))
xm = lb.riso_med
ax.fill_between(xm, lb.s_q25, lb.s_q75, color=C[0], alpha=0.2, linewidth=0, label="observed IQR")
ax.plot(xm, lb.s_med, "o-", color=C[0], ms=4, label="observed median")
ax.plot(xm, lb.s_pred, "s--", color=C[1], ms=3.5, label="two-component model")
ax.axhline(0.5, color=INK2, lw=0.8, ls=":"); ax.axhline(loc["s_wet_fit"], color=C[1], lw=0.8, ls=":")
ax.text(300, 0.505, "uniform leakage", fontsize=6.5, ha="right", va="bottom", color=INK2)
ax.text(1.4, loc["s_wet_fit"] - 0.006, f"wet centroid $s_w$={loc['s_wet_fit']:.3f}", fontsize=6.5, ha="left", va="top")
ax.set_xscale("log"); ax.set_xlabel("$R_{iso}$ (k$\\Omega$)"); ax.set_ylabel("Earth-potential point $s^*$ (from PV$-$ pole)")
ax.legend(fontsize=6.5, loc="upper left"); ax.set_ylim(0.28, 0.58)
save(fig, "Fig7_locator")

