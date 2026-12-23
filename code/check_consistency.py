"""Numerical consistency audit of the published results (fourth internal review). Runs in seconds on results/*.json only.

Checks arithmetic that the manuscript and supplement report, so that a reader can verify the reported numbers without the plant data.
Exit code 1 if any check fails.
"""
import sys
from common import *

r2 = load_json("review2.json"); r4 = load_json("review4.json"); xe = load_json("external.json"); mm = load_json("moisture_memory.json")
av = load_json("availability.json")
fails = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok: fails.append(name)

# 1 satellite baseline: loss = (trip + gate) / energy
for k in ["main_records_external_baseline", "gap_records_external_baseline", "all_records_external_baseline"]:
    v = xe["available_power"][k]; calc = 100 * (v["trip_kWh"] + v["gate_kWh"]) / (1000 * v["E_MWh"])
    check(f"S24 {k} loss", abs(calc - v["loss_pct"]) < 1e-9, f"{calc:.4f} vs {v['loss_pct']:.4f}")
xc = xe["available_power"]["common_timestamps"]
check("S24 common timestamps are a subset of the main data set", xc["n_records"] <= xc["main_data_set"]["n_records"],
      f"{xc['n_records']} <= {xc['main_data_set']['n_records']}")
# 2 wet-state ratio 2024/2020 from unrounded medians
wm = mm["wet_dawn_trend_2020_2024"]["median_by_year"]; ratio = wm["2024"] / wm["2020"]
check("wet-state ratio 2024/2020 rounds to 3.3", round(ratio, 1) == 3.3, f"{wm['2024']:.4f}/{wm['2020']:.4f} = {ratio:.3f}")
# 3 ratio of medians, conserving model
QC = r2["monte_carlo_conserving"]["quantiles"]; rm = QC["string_100"]["0.5"] / QC["central_702"]["0.5"]
check("ratio of medians 100 kW / central", abs(rm - r2["monte_carlo_conserving"]["ratio_of_medians_string100_central"]) < 1e-9, f"{rm:.3f}")
# 4 fine grid reproduces the s13 boundary refinement at the shared sizes
BR = r2["sizing_uncertainty"]["boundary_refinement"]
for row in r4["fine_grid"]["table"]:
    key = f"{row['design']}|{row['units']}"
    if key in BR:
        check(f"fine grid reproduces s13 at {key}", abs(row["p_comply"] - BR[key]["p_comply"]) < 1e-12, f"{row['p_comply']:.4f} vs {BR[key]['p_comply']:.4f}")
# 5 strict holdout: t_m chosen on training years equals the reported one
for src, v in xe["memory"]["models"].items():
    tsel = max(v["train_loyo_r2_by_tm"], key=v["train_loyo_r2_by_tm"].get)
    check(f"{src} strict-holdout t_m selected on 2021-2023 only", int(tsel) == v["holdout2024_t_m_selected_on_training"],
          f"t_m = {tsel} h, holdout R2 = {v['holdout2024_r2_strict']:.3f}")
# 6 Monte Carlo sizes
check("Monte Carlo draws (conserving, beta-model) = 10,000", r2["monte_carlo_conserving"]["n"] == 10000 and r2["monte_carlo_v2"]["n"] == 10000)
# 7 admissible sizes in Table 6 never shown above the plant capacity unflagged
over = {k: v for k, v in av["admissible_block_kWp"].items() if v > 702}
print(f"INFO  deterministic sizes above 702 kWp (shown as 702* in Table 6): {over}")
# 8 cross-plant benchmarks (benchmark.json)
bm = load_json("benchmark.json"); pf = bm["plos_flood"]; td = bm["romania_startup"]["temporal_dependence"]["12"]
for c, q in pf["concentration"].items():
    check(f"benchmark {c}: N_eff = 1/HHI and f_eff = N_eff/K", abs(q["N_eff"] - 1 / q["HHI"]) < 1e-9 and abs(q["f_eff"] - q["N_eff"] / q["K"]) < 1e-9,
          f"N_eff {q['N_eff']:.2f}, f_eff {q['f_eff']:.3f}")
f12 = bm["romania_startup"]["by_tau"]["12"]["delay_factor_per10pct"]
check("benchmark minutes = (20+5)*factor - 25", abs(td["effect_minutes_at_20min"] - (25 * f12 - 25)) < 1e-9, f"{td['effect_minutes_at_20min']:.2f} min")
check("benchmark HAC and block-bootstrap CIs exclude 1", td["hac_ci95_factor"][0] > 1 and td["block_bootstrap"]["ci95_factor"][0] > 1)
# 9 fine-grid admissibility rules re-derived from the exported CSV with the unit-tested Wilson interval
import pandas as pd
from sim_kernels import wilson
fg = pd.read_csv(os.path.join(R, "sizing_compliance_fine_grid.csv"))
for dn, g in fg.groupby("design"):
    k = (g.p_comply * g.n).round().astype(int)
    lo = [wilson(int(a), int(b))[0] for a, b in zip(k, g.n)]
    pt = g.P_kWp[g.p_comply >= 0.9].max() if (g.p_comply >= 0.9).any() else None
    cv = g.P_kWp[[l >= 0.9 for l in lo]].max() if any(l >= 0.9 for l in lo) else None
    rr = r4["fine_grid"]["results"][dn]
    check(f"fine grid {dn}: largest admissible re-derived from CSV", (pt == rr["largest_point"]) and (cv == rr["largest_conservative"]),
          f"point {pt}, conservative {cv}")
# 10 protection-logic sensitivity (s18): variant V0 (original logic) on the s16 seeds reproduces the fine-grid compliance exactly
sc = load_json("simulator_checks.json")
tab = {(r["design"], int(r["units"])): r["p_comply"] for r in r4["fine_grid"]["table"]}
for key, v in sc["sizing"]["results"]["V0_original"].items():
    dn, kk = key.split("|")
    if (dn, int(kk)) in tab:
        check(f"s18 V0 reproduces s16 at {key}", abs(v["p_comply"] - tab[(dn, int(kk))]) < 1e-12, f"{v['p_comply']:.4f}")
# 11 combined variant V6 (s18c): its V0 baseline reproduces the s18 paired draws exactly
if "combined_V6" in sc:
    check("s18c V0 baseline reproduces the s18 paired draws", sc["combined_V6"]["reproduces_s18_V0_max_abs_diff"] < 1e-9,
          f"{sc['combined_V6']['reproduces_s18_V0_max_abs_diff']:.1e} pp")
else:
    check("s18c combined variant V6 present in simulator_checks.json", False)
# 12 tenth review: attribution checks (s19) and whole-string deterministic limits (s12b)
ac = load_json("attribution_checks.json")
check("s19 dew-gate multiplier 1.5 reproduces the main event-attributed loss", ac["dew_gate_multiplier"]["reproduces_main"])
check("s19 published baseline refit reproduces P_b2 exactly", ac["baseline_refit"]["results"]["as_published"]["reproduces_P_b2"] == 0.0)
E_act_kWh = load_json("availability.json")["E_actual_MWh"] * 1000
for k, v in list(ac["dew_gate_multiplier"]["results"].items()) + [(f"refit {k}", v["event_loss"]) for k, v in ac["baseline_refit"]["results"].items()]:
    check(f"S28 {k}: trip + dew-gated = total and % of actual consistent",
          abs(v["trip_kWh"] + v["gate_kWh"] - v["total_kWh"]) < 1e-6 and abs(100 * v["total_kWh"] / E_act_kWh - v["pct_of_actual"]) < 1e-9)
mvals = [ac["dew_gate_multiplier"]["results"][f"b2|m={m}"]["total_kWh"] for m in (1.0, 1.25, 1.5, 2.0, 3.0)]
check("S28 dew-gated loss does not decrease with the multiplier, and the no-R_iso variant is the largest",
      all(b >= a - 1e-9 for a, b in zip(mvals, mvals[1:])) and ac["dew_gate_multiplier"]["results"]["b2|no_riso_condition"]["total_kWh"] >= mvals[-1])
for k, v in ac["baseline_refit"]["results"].items():
    if k == "as_published": continue
    c_ = v["common_days"]
    check(f"S28 refit {k}: fallback share ≤ 10% of the event loss; on own-fit days variant within 0.01 pp of main",
          v["share_event_loss_on_fallback_records"] <= 0.10 and abs(c_["loss_pct_variant"] - c_["loss_pct_main"]) < 0.01,
          f"fallback {100*v['share_event_loss_on_fallback_records']:.1f}%")
for k, v in ac["baseline_refit"]["results"].items():
    parts = [v["share_event_loss_on_own_fit_days"], v["share_event_loss_on_running_median"], v["share_event_loss_on_fallback_records"]]
    check(f"S28 refit {k}: own-fit + running-median + fallback shares = 100% and each within [0, 1]",
          abs(sum(parts) - 1) < 1e-9 and all(0 <= p_ <= 1 for p_ in parts), " / ".join(f"{100*p_:.1f}" for p_ in parts))
dw =load_json("deterministic_whole_strings.json"); av_ = load_json("availability.json")["admissible_block_kWp"]
for dn, v in dw.items():
    for t, r in v["targets"].items():
        ok = r["largest_whole_kWp"] <= r["continuous_limit_kWp"] + 1e-9 and (r["loss_at_next"] is None or r["loss_at_next"] > float(t))
        check(f"s12b {dn} target {t}%: whole-string limit {r['largest_whole_kWp']:.0f} kWp ≤ continuous {r['continuous_limit_kWp']:.1f} kWp and next string fails", ok)
# 13 fifteenth review: s20, s20b, s20c
nv = load_json("novelty.json"); rgj = load_json("regime.json")
ex = nv["exceedance"]
check("S29 static simulator without hysteresis equals L0 (ratio 1 at all tolerances)",
      all(abs(r - 1) < 1e-9 for r in ex["dynamic"]["continuous_nohyst_d0"]["ratio_to_static"].values()))
for k, v in ex["subsets"].items():
    la = [v["L_at"][t] for t in ("0.5", "1", "1.23", "2", "3", "5")]
    check(f"S29 {k}: L0 non-increasing in tau and tau(1%) <= tau(0.1%)", all(b <= a + 1e-12 for a, b in zip(la, la[1:]))
          and (v["tau_L1pct"] is None or v["tau_L0p1pct"] is None or v["tau_L1pct"] <= v["tau_L0p1pct"]))
for src, r_ in nv["memory_comparison"]["results"].items():
    for sp in ("forward_2024", "loyo"):
        v = r_[sp]; d = v["M2_vs_M1"]
        check(f"S30 {src} {sp}: dR2(M2-M1) equals R2 difference and lies in its CI",
              abs(d["dR2"] - (v["r2"]["M2"] - v["r2"]["M1"])) < 1e-9 and d["dR2_ci"][0] <= d["dR2"] <= d["dR2_ci"][1])
mk = nv["masking"]
AVE = load_json("availability.json")["event_attributed_loss"]
for b in ("b1", "b2", "b3"):
    v = mk["all"][b]; sc = mk["step_corrected"][b]
    check(f"S31 {b}: bias inside its event-date CI; pooled bias of the step correction equals the window bias",
          v["ci"][0] <= v["bias_pct"] <= v["ci"][1] and abs(sc["pooled"]["biases_pct"][0] - v["bias_pct"]) < 1e-9)
    check(f"S31 {b}: uncorrected event loss equals availability.json", abs(sc["event_loss_pct"] - AVE[b]["pct_of_actual"]) < 1e-12)
    # for b > 0: max(P/(1+b) - Pac, 0) <= max(P - Pac, 0)/(1+b) = max(P/(1+b) - Pac/(1+b), 0), so the step-level loss is <= loss/(1+b), with
    # equality when P_ac = 0; every adjusted loss lies below the unadjusted one and inside its CI
    for s in ("pooled", "kind", "kind_x_start"):
        r = sc[s]
        check(f"S31 {b} {s}: adjusted loss below unadjusted, inside its CI", r["corrected_loss_pct"] <= sc["event_loss_pct"] + 1e-12
              and r["ci"][0] - 1e-12 <= r["corrected_loss_pct"] <= r["ci"][1] + 1e-12)
    check(f"S31 {b}: pooled step-level adjustment <= simple ratio loss/(1+b) (b > 0; equality only if P_ac = 0 on all event records)",
          sc["pooled"]["biases_pct"][0] <= 0 or sc["pooled"]["corrected_loss_pct"] <= sc["pooled"]["simple_ratio_loss_pct"] + 1e-12)
check("S31 window counts: matched <= found; cells partition the matched windows",
      mk["n_windows_matched"] <= mk["n_windows"] and sum(mk["by_cell"][c]["b2"]["n_windows"] for c in mk["by_cell"]) == mk["n_windows_matched"])
mr = rgj["mc_reversal"]
check("S32 MC reversal: bin counts sum to 10,000 and the simulated blocks are whole strings",
      all(sum(v["n_by_ratio"].values()) == 10000 and all(abs(k / 6 - round(k / 6)) < 1e-9 for k in v["block_kWp_simulated"]) for v in mr.values()))
cs = ex["common_season"]["by_year"]
check("S29 common-season tolerance rises from 2021 to 2024 (energy-weighted and equal-month)",
      cs["2024"]["energy_weighted"]["tau_L1pct"] > cs["2021"]["energy_weighted"]["tau_L1pct"] and cs["2024"]["equal_month"]["tau_L1pct"] > cs["2021"]["equal_month"]["tau_L1pct"])
rm_ = rgj["regime_map"]
check("S32 central loss of the regime map equals the conserving uniform central loss (Table S14)",
      abs(rm_["central_loss_pct"] - load_json("review2.json")["conserving"]["by_concentration"]["uniform"]["central_702"]["median"]) < 1e-9)
check("S33 identical dry/wet weights reproduce the one-component model",
      abs(rgj["dry_wet_allocation"]["check_identical_weights"]["two_component"] - rgj["dry_wet_allocation"]["check_identical_weights"]["one_component"]) < 1e-9)
hdj = load_json("heldout_design.json")
check("S34 held-out design reproduces the s13 2024 sizing curve", hdj["reproduction_s13_2024"]["max_abs_diff_pp"] < 1e-9,
      f"{hdj['reproduction_s13_2024']['max_abs_diff_pp']:.1e}")
hrj = load_json("heldout_refine.json"); hsj = load_json("heldout_summary.json")
check("S34 10,000-draw held-out test reproduces the 1,000-draw test (float32 month numerators)", hrj["reproduction_s20c"]["max_rel_diff"] < 1e-5,
      f"{hrj['reproduction_s20c']['max_rel_diff']:.1e}")
for r in hsj["results"]:
    full = [x for x in hrj["results"] if x["scheme"] == r["scheme"] and x["design_years"] == r["design_years"] and x["test_years"] == r["test_years"]
            and x["design"] == r["design"]][0]
    for rule in ("point", "conservative"):
        s = r[rule]
        if s is None: continue
        k = str(int(s["size_kWp"]))
        ok = abs(full["p_design_by_kWp"][k] - s["p_design"]) < 1e-12 and abs(full["p_test_by_kWp"][k] - s["p_test"]) < 1e-12 \
             and (s["p_design"] >= 0.9 if rule == "point" else s["p_design_wilson"][0] >= 0.9) and s["point_met"] == (s["p_test"] >= 0.9)
        check(f"S34 {r['scheme']} {r['design_years']}->{r['test_years']} {r['design']} {rule}: selection and test P consistent", ok)
    e = r.get("extended")
    if r["scheme"] == "independent" and r["design"] == "low_R_continuous" and e and e["point"]:
        k = str(int(e["point"]["size_kWp"]))
        check(f"S34 extended {r['design_years']}->{r['test_years']}: values from s20d and the size fails in the test year (as stated)",
              abs(full["p_test_by_kWp"][k] - e["point"]["p_test"]) < 1e-12 and not e["point"]["point_met"], f"{k} kWp p {e['point']['p_test']:.3f}")
print(f"\n{len(fails)} failure(s)"); sys.exit(1 if fails else 0)
