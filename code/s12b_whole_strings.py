"""s12b - Deterministic block-size limits expressed in whole 6 kWp strings (tenth internal review, item 5).

s12 finds the deterministic admissible block size by continuous bisection (beta = 1, 2024 leakage, F = 1). The plant's physical unit is the
24-module string of 6 kWp, so this script evaluates the same loss function at whole-string block sizes k x 6 kWp and reports the largest k that
meets each loss target. Output: results/deterministic_whole_strings.json
"""
import numpy as np
from avail_core import *

UNIT = 6.0
m24 = YR == 2024
DES = {"low_R_continuous": dict(R=R_T, mode=0, G0b="G0", d=0), "TL_startup": dict(R=R_TL, mode=1, G0b=0.0, d=1),
       "TL_continuous": dict(R=R_TL, mode=0, G0b=0.0, d=1)}
cont = load_json("availability.json")["admissible_block_kWp"]
out = {}
for dn, des in DES.items():
    kmax = 117 if dn == "low_R_continuous" else 20
    L = {k: float(loss(arch_off({**des, "P": k * UNIT}, F=1.0), mask=m24)) for k in range(1, kmax + 1)}
    res = {}
    for tgt in (0.5, 1.0, 2.0):
        ok = [k for k, v in L.items() if v <= tgt]
        # largest k such that every smaller whole-string size also passes (the loss rises with block size)
        kk = 0
        for k in range(1, kmax + 1):
            if L[k] <= tgt: kk = k
            else: break
        res[str(tgt)] = dict(continuous_limit_kWp=cont[f"{dn}|2024|{tgt}"], largest_whole_strings=kk, largest_whole_kWp=kk * UNIT,
                             loss_at_largest=L.get(kk), loss_at_next=L.get(kk + 1), any_larger_passing=bool(ok and max(ok) > kk))
    out[dn] = dict(loss_by_strings={str(k): v for k, v in L.items()}, targets=res)
save_json(out, "deterministic_whole_strings.json")
print({dn: {t: (r["continuous_limit_kWp"], r["largest_whole_kWp"], round(r["loss_at_largest"] or 0, 3)) for t, r in v["targets"].items()} for dn, v in out.items()})
