"""s18b - Restart-delay length and start-up re-qualification (seventh internal review, item 4.4).

In the Monte Carlo the restart delay is d = 0 or 1 record, and the delay counts the qualifying record itself, so re-qualification during
the delay (variant V2 of s18) has no record to act on there. This step evaluates the base-case archetypes (beta = 1 and the conserving
model with uniform and alpha = 1 allocations, 2024 and full record) for longer delays, d = 1, 3, 6 and 12 records (5-60 min), under the
original one-shot logic (V0), with re-qualification (V2) and with delays in elapsed time (V3). Output: adds "long_delay" to
results/simulator_checks.json.
"""
import numpy as np
from cons_core import *
import sim_kernels

sc = load_json("simulator_checks.json")
V = {"V0": dict(cont_reset=True, requal=False, timebased=False, gap_reset=0), "V2": dict(cont_reset=True, requal=True, timebased=False, gap_reset=0),
     "V3": dict(cont_reset=True, requal=False, timebased=True, gap_reset=0)}
W1 = np.random.default_rng(7).dirichlet(np.full(NU, 1.0))
out = {}
for d in [1, 3, 6, 12]:
    for v, o in V.items():
        sim_kernels.SIMOPT.update(o); r = {}
        for k in ["central_702", "string_100", "string_25", "string_100_cont"]:
            a = dict(ARCH[k]); a["d"] = d
            r[f"beta1|{k}"] = loss(arch_off(a))
            r[f"cons_uniform|{k}"] = ca_loss(k, weights("uniform"), 0, d=d)
            r[f"cons_alpha1|{k}"] = ca_loss(k, W1, 0, d=d)
        out[f"d={d}|{v}"] = r
sim_kernels.SIMOPT.update(sim_kernels.SIMOPT_DEFAULT)
sc["long_delay"] = dict(note="full record, base parameters; d in records of 5 min, counted from the qualifying record", results=out)
save_json(sc, "simulator_checks.json")
for k, r in out.items(): print(k, {kk: round(vv, 3) for kk, vv in r.items() if kk.startswith("cons_uniform")})
