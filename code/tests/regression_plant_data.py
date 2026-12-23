"""Regression check that needs the plant data (work/ files from s01-s03): the refactored simulator (sim_kernels, default options)
must reproduce the stored 2023-2024 results of s14 exactly. Run from code/: python tests/regression_plant_data.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cons_core import *
import sim_kernels

assert sim_kernels.SIMOPT == sim_kernels.SIMOPT_DEFAULT
r3 = load_json("review3.json")["years_2023_2024"]; m34 = YR >= 2023; bad = 0
for k in ["central_702", "string_100", "string_50", "string_25", "string_100_cont", "residential_5"]:
    v = loss(arch_off(ARCH[k]), mask=m34); ok = v == r3["beta1_model"][k]; bad += not ok
    print(("PASS" if ok else "FAIL"), "beta-model", k, v)
ctx = make_ctx(m34)
for k in ["central_702", "central_per_array"]:
    v = ca_loss(k, weights("uniform"), 0, ctx=ctx); ok = v == r3["conserving"]["uniform"][k]; bad += not ok
    print(("PASS" if ok else "FAIL"), "conserving uniform", k, v)
print(f"{bad} failure(s)"); sys.exit(1 if bad else 0)
