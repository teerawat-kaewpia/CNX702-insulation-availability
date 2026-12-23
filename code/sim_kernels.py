"""sim_kernels - data-free kernels of the insulation-protection simulator (seventh internal review).

Split from avail_core.sim and cons_core.sys_num/block_maps so that the switching logic, the conductance-conserving allocation and the
Wilson interval can be unit-tested without plant data (tests/). With the default options (SIMOPT_DEFAULT) the kernels reproduce the
original logic exactly.

Switching logic per monitored block b and record i (G_b in uS, G_t = 1000/R_trip, G_c = 1000/(R_trip*h)):
  mode 0, continuous monitor:  ON -> OFF when G_b > G_t; OFF -> ON when G_b < G_c, then `dsteps` further records offline (restart delay).
  mode 1, start-up test only:  offline until the first record of the day with p > 0 and G_b < G_t (one-shot test), then `dsteps`
                               records offline; afterwards online for the rest of the day whatever G_b does.
Options (sensitivity analyses):
  cont_reset  True  = the continuous monitor's state is cleared at each calendar-day change (midnight, in darkness) - original.
              False = the continuous monitor's state and delay carry over midnight; the start-up test is still repeated each day.
  requal      False = one-shot start-up test followed by the delay - original.
              True  = the start-up qualification must hold during the delay: if G_b > G_t before the delay ends, the test restarts.
  timebased   False = delays are counted in records - original.
              True  = delays are counted in elapsed 5-min steps (el[i] = steps since the previous record), so a gap shortens the wait.
  gap_reset   0     = data gaps are ignored - original.
              n > 0 = after a gap of >= n steps the state is cleared as at a new day (the inverter re-qualifies after the gap).
"""
import numpy as np
from numba import njit

SIMOPT_DEFAULT = dict(cont_reset=True, requal=False, timebased=False, gap_reset=0)
SIMOPT = dict(SIMOPT_DEFAULT)          # mutated in place by sensitivity scripts; never rebound


@njit(cache=True)
def _step(Gb, Gt, Gc, mode, dsteps, pi, state, started, wait, requal):
    """One record of the switching logic. Returns (off, state, started, wait)."""
    off = False
    if mode == 0:
        if state:
            if Gb < Gc:
                state = False; wait = dsteps
        elif Gb > Gt:
            state = True; wait = 0
        if state:
            off = True
        elif wait > 0:
            off = True; wait -= 1
    else:
        if requal and started and wait > 0 and Gb > Gt:
            started = False; wait = 0
        if not started:
            if pi > 0.0 and Gb < Gt:
                started = True; wait = dsteps
        if not started:
            off = True
        elif wait > 0:
            off = True; wait -= 1
    return off, state, started, wait


@njit(cache=True)
def _boundary(i, day, el, prev, mode, state, started, wait, cont_reset, timebased, gap_reset):
    """Day change, gap and elapsed-time handling before record i."""
    if day[i] != prev:
        # the start-up test is always repeated each day; a continuous monitor keeps state and remaining delay only if cont_reset is False
        if cont_reset or mode == 1:
            state = False; started = False; wait = 0
        prev = day[i]
    if gap_reset > 0 and el[i] >= gap_reset:
        state = False; started = False; wait = 0
    if timebased and el[i] > 1 and wait > 0:
        wait = max(wait - (el[i] - 1), 0)
    return prev, state, started, wait


@njit(cache=True)
def sim_core(Gb, Gt, Gc, mode, dsteps, day, p, el, cont_reset, requal, timebased, gap_reset):
    n = len(Gb); off = np.zeros(n, np.bool_)
    state = False; started = False; wait = 0; prev = -1
    for i in range(n):
        prev, state, started, wait = _boundary(i, day, el, prev, mode, state, started, wait, cont_reset, timebased, gap_reset)
        o, state, started, wait = _step(Gb[i], Gt, Gc, mode, dsteps, p[i], state, started, wait, requal)
        off[i] = o
    return off


@njit(cache=True)
def sys_num_core(GA, LI, Wm, Cm, G0b, Gt, Gc, mode, dsteps, day, p, wt, el, cont_reset, requal, timebased, gap_reset):
    """Same switching logic for every block b with G_b = G0b + GA*W[b]; returns sum of p * c_b * offline * wt."""
    n = len(GA); num = 0.0
    for b in range(Wm.shape[0]):
        if Cm[b].max() == 0.0: continue
        state = False; started = False; wait = 0; prev = -1
        for i in range(n):
            prev, state, started, wait = _boundary(i, day, el, prev, mode, state, started, wait, cont_reset, timebased, gap_reset)
            o, state, started, wait = _step(G0b + GA[i] * Wm[b, LI[i]], Gt, Gc, mode, dsteps, p[i], state, started, wait, requal)
            if o: num += p[i] * Cm[b, LI[i]] * wt[i]
    return num


@njit(cache=True)
def sys_num2_core(GD, GW, LI, Wd, Ww, Cm, G0b, Gt, Gc, mode, dsteps, day, p, wt, el, cont_reset, requal, timebased, gap_reset):
    """Two-component allocation (fifteenth review): G_b = G0b + GD*Wd[b] + GW*Ww[b] (dry and moisture-activated parts with separate weights).
    With Wd == Ww this equals sys_num_core with GA = GD + GW."""
    n = len(GD); num = 0.0
    for b in range(Wd.shape[0]):
        if Cm[b].max() == 0.0: continue
        state = False; started = False; wait = 0; prev = -1
        for i in range(n):
            prev, state, started, wait = _boundary(i, day, el, prev, mode, state, started, wait, cont_reset, timebased, gap_reset)
            o, state, started, wait = _step(G0b + GD[i] * Wd[b, LI[i]] + GW[i] * Ww[b, LI[i]], Gt, Gc, mode, dsteps, p[i], state, started, wait, requal)
            if o: num += p[i] * Cm[b, LI[i]] * wt[i]
    return num


@njit(cache=True)
def sys_num_month_core(GA, LI, Wm, Cm, G0b, Gt, Gc, mode, dsteps, day, p, mi, nmon, el, cont_reset, requal, timebased, gap_reset):
    """As sys_num_core with unit weights, but the numerator is accumulated per month index mi (0..nmon-1). Month weights can then be applied
    afterwards: sum_m w_m * out[m] equals sys_num_core with wt = w[mi] (the switching state does not depend on the weights)."""
    n = len(GA); out = np.zeros(nmon)
    for b in range(Wm.shape[0]):
        if Cm[b].max() == 0.0: continue
        state = False; started = False; wait = 0; prev = -1
        for i in range(n):
            prev, state, started, wait = _boundary(i, day, el, prev, mode, state, started, wait, cont_reset, timebased, gap_reset)
            o, state, started, wait = _step(G0b + GA[i] * Wm[b, LI[i]], Gt, Gc, mode, dsteps, p[i], state, started, wait, requal)
            if o: out[mi[i]] += p[i] * Cm[b, LI[i]]
    return out


def block_maps_core(w, k, o, NL, unit, nu):
    """Conductance-conserving allocation (Eq. 4): units 0..n-1 of each capacity level are grouped into blocks of k units with offset o;
    the weights of the connected units are renormalised to sum to 1. Returns weight and capacity matrices [block, level]."""
    nb = int(np.ceil((nu + o) / k)); Wm = np.zeros((nb, len(NL))); Cm = np.zeros((nb, len(NL)))
    for li, n in enumerate(NL):
        ww = w[:n]; s = ww.sum(); ww = ww / s if s > 1e-12 else np.full(n, 1.0 / n)
        bi = (np.arange(n) + o) // k
        Wm[:, li] = np.bincount(bi, weights=ww, minlength=nb); Cm[:, li] = np.bincount(bi, minlength=nb) * unit
    return Wm, Cm


def elapsed_steps(t, step_min=5.0):
    """Elapsed 5-min steps since the previous record (1 for regular sampling, >1 after a gap); first record = 1."""
    t = np.asarray(t, dtype="datetime64[s]").astype(np.int64)
    el = np.ones(len(t), np.int64)
    if len(t) > 1:
        el[1:] = np.maximum(np.round(np.diff(t) / (60.0 * step_min)).astype(np.int64), 1)
    return el


def wilson(k, n, z=1.96):
    p = k / n; dd = 1 + z * z / n; c = (p + z * z / (2 * n)) / dd; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd
    return [float(c - h), float(c + h)]


def opts():
    o = SIMOPT
    return bool(o["cont_reset"]), bool(o["requal"]), bool(o["timebased"]), int(o["gap_reset"])
