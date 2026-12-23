"""cons_core - conductance-conserving allocation (Eq. 4), split from s13 without change in logic.
make_ctx(bext): full-plant extrapolation G_tot = G_arr * (702/P_obs)**bext (bext = 1 in the main analysis)."""
import numpy as np
from numba import njit
from avail_core import *

rng2 = np.random.default_rng(1303)
UNIT = 6.0; NU = int(round(KWP_FULL / UNIT))
LEV = np.unique(KWP); NL = np.round(LEV / UNIT).astype(int)
LI702 = int(np.searchsorted(LEV, KWP_FULL)); assert LEV[LI702] == KWP_FULL
def make_ctx(mask=None, bext=1.0):
    # full-plant evaluation (as for the beta-model architectures): the observed array conductance is extrapolated to 702 kWp in proportion
    # to capacity, G_tot = G_arr * 702 / P_obs, and distributed over all 117 units; the loss denominator is p * 702
    m = np.ones(len(x), bool) if mask is None else mask
    return dict(G=GLEAK[m], SC=(KWP_FULL / KWP[m]) ** bext, LI=np.full(int(m.sum()), LI702), KWP=np.full(int(m.sum()), KWP_FULL), DAY=DAY[m], MIDX=MIDX[m],
                PB={b: PB[b][m] for b in BASE}, EL=elapsed_steps(x.t.values[m]))
CTX = make_ctx()

def weights(kind, alpha=None, rg=rng2):
    if kind == "uniform": return np.ones(NU)
    if kind == "single_array": w = np.zeros(NU); w[:13] = 1.0; return w
    return rg.dirichlet(np.full(NU, alpha))

def block_maps(w, k, o):
    return block_maps_core(w, k, o, NL, UNIT, NU)          # kernel in sim_kernels.py (unit-tested)

def sys_num(GA, LI, Wm, Cm, G0b, Gt, Gc, mode, dsteps, day, p, wt, el=None):
    """Same switching logic as avail_core.sim, run for every block; returns sum of p*c_b*offline*wt."""
    el = np.ones(len(GA), np.int64) if el is None else el
    return sys_num_core(GA, LI, Wm, Cm, float(G0b), float(Gt), float(Gc), int(mode), int(dsteps), day, p, wt, el, *opts())

def sys_loss(ctx, w, k, o, R, mode, d, G0b, G0s=G0, h=HYST, base=MAIN, F=1.0, wmon=None):
    p = ctx["PB"][base]; GA = np.maximum(ctx["G"] - G0s, 0.0) * ctx["SC"] * F
    wt = np.ones(len(p)) if wmon is None else wmon[ctx["MIDX"]].astype(float)
    Wm, Cm = block_maps(w, k, o)
    num = sys_num(GA, ctx["LI"], Wm, Cm, float(G0b), 1000.0 / R, 1000.0 / (R * h), int(mode), int(d), ctx["DAY"], p, wt, ctx["EL"])
    return float(100 * num / np.sum(p * ctx["KWP"] * wt))

CA = {"central_702": dict(k=117, R=R_T, mode=0, d=0, G0b="G0", aligned=True), "central_480": dict(k=80, R=R_T, mode=0, d=0, G0b="G0"),
      "central_per_array": dict(k=13, R=R_T, mode=0, d=0, G0b="G0", aligned=True),
      "string_100": dict(k=20, R=R_TL, mode=1, d=1, G0b=0.0), "string_50": dict(k=10, R=R_TL, mode=1, d=1, G0b=0.0),
      "string_25": dict(k=5, R=R_TL, mode=1, d=1, G0b=0.0), "string_100_cont": dict(k=20, R=R_TL, mode=0, d=1, G0b=0.0),
      "residential_5": dict(k=1, R=20.0, mode=1, d=1, G0b=0.0)}
def ca_loss(name, w, o, ctx=CTX, **kw):
    a = CA[name]; G0s = kw.pop("G0s", G0)
    G0b = G0s if a["G0b"] == "G0" else a["G0b"]
    return sys_loss(ctx, w, kw.pop("k", a["k"]), 0 if a.get("aligned") else o, kw.pop("R", a["R"]), a["mode"], kw.pop("d", a["d"]),
                    kw.pop("G0b", G0b), G0s=G0s, **kw)
