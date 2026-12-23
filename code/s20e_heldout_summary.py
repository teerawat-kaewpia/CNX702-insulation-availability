"""s20e - Summary of the 10,000-draw held-out test (s20d) on the candidate set of the fine-grid sizing (Table S15c, s16).

s20d evaluates every whole-string size; above half the plant a block of k strings with an offset splits the 117 strings into two blocks
(k - o and 117 - k + o strings), so compliance is not monotone in k there. The fine-grid sizing of Table S15c (s16) used 360-576 kWp in 6 kWp
steps plus the undivided 702 kWp block; the same candidate set and rules are applied here (point: P >= 0.9; conservative: Wilson lower bound
>= 0.9). The "shared" month weights of s20c can leave a year without any month; such draws have no defined loss and are counted here.
Output: results/heldout_summary.json
"""
import numpy as np
from common import *
from sim_kernels import wilson

hr = load_json("heldout_refine.json"); NS = hr["n_draws"]
CAND = {"low_R_continuous": [6 * k for k in range(60, 97)] + [702], "TL_startup": [6, 12, 18], "TL_continuous": [6, 12, 18]}
out = []
for r in hr["results"]:
    cand = CAND[r["design"]]
    pd_ = {int(k): v for k, v in r["p_design_by_kWp"].items()}; pt_ = {int(k): v for k, v in r["p_test_by_kWp"].items()}
    s = dict(scheme=r["scheme"], design_years=r["design_years"], test_years=r["test_years"], design=r["design"])
    for rule in ("point", "conservative"):
        ok = [c for c in cand if (pd_[c] >= 0.9 if rule == "point" else wilson(round(pd_[c] * NS), NS)[0] >= 0.9)]
        if not ok: s[rule] = None; continue
        c = max(ok); k_te = round(pt_[c] * NS); lo, hi = wilson(k_te, NS)
        s[rule] = dict(size_kWp=float(c), p_design=pd_[c], p_design_wilson=wilson(round(pd_[c] * NS), NS), p_test=pt_[c], p_test_wilson=[lo, hi],
                       point_met=bool(pt_[c] >= 0.9), conservative_met=bool(lo >= 0.9))
    okt = [c for c in cand if pt_[c] >= 0.9]; okc = [c for c in cand if wilson(round(pt_[c] * NS), NS)[0] >= 0.9]
    s["test_optimal_point_kWp"] = float(max(okt)) if okt else None
    s["test_optimal_conservative_kWp"] = float(max(okc)) if okc else None
    # sensitivity: extended candidate set (every whole-string size evaluated by s20d, 360-702 kWp), same rules
    s["extended"] = {rule: r[rule] for rule in ("point", "conservative")}
    s["extended"]["test_optimal_point_kWp"] = r["test_optimal_point_kWp"]
    out.append(s)
    print(s["scheme"], s["design_years"], s["test_years"], s["design"],
          {k: (s[k]["size_kWp"], round(s[k]["p_design"], 3), round(s[k]["p_test"], 3), [round(c, 3) for c in s[k]["p_test_wilson"]]) if s[k] else None
           for k in ("point", "conservative")}, s["test_optimal_point_kWp"], s["test_optimal_conservative_kWp"])
# draws without a defined loss under the shared month weights (no month of the period resampled)
z = np.load(os.path.join(W, "heldout_refine_months.npz")); UM = z["UM"]; UMY = (UM - 1) // 12
den = {y: (z["DENM"][z["BASEI"]] * z["WSH"] * (UMY == y)).sum(1) for y in (2021, 2022, 2023, 2024)}
undefined = {int(y): int((v <= 0).sum()) for y, v in den.items()}
print("shared scheme: draws with zero weight in the year", undefined)
save_json(dict(n_draws=NS, candidate_kWp={k: v for k, v in CAND.items()}, results=out, shared_undefined_draws_by_year=undefined,
               note="candidate set and rules of Table S15c; primary scheme = independent design/test month bootstraps"), "heldout_summary.json")
