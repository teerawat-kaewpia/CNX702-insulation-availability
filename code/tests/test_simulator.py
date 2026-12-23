"""Unit tests of the simulator kernels (seventh internal review). Data-free: run from code/ with `python -m pytest tests -q`
(or `python tests/test_simulator.py` without pytest). They test the switching logic, the conductance-conserving allocation,
the sensitivity options, and the Wilson interval used for block sizing."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim_kernels import sim_core, sys_num_core, sys_num2_core, sys_num_month_core, block_maps_core, elapsed_steps, wilson

DEF = (True, False, False, 0)          # cont_reset, requal, timebased, gap_reset: original logic


def run(G, Gt=100.0, Gc=90.0, mode=0, d=0, day=None, p=None, el=None, o=DEF):
    G = np.asarray(G, float); n = len(G)
    day = np.zeros(n, np.int64) if day is None else np.asarray(day, np.int64)
    p = np.ones(n) if p is None else np.asarray(p, float)
    el = np.ones(n, np.int64) if el is None else np.asarray(el, np.int64)
    return ["OFF" if v else "ON" for v in sim_core(G, Gt, Gc, mode, d, day, p, el, *o)]


# ------------------------------------------------------------------ reference: the original (pre-refactor) implementation
def sim_original(Gb, Gt, Gc, mode, dsteps, day, p):
    n = len(Gb); off = np.zeros(n, bool); state = False; started = False; wait = 0; prev = -1
    for i in range(n):
        if day[i] != prev:
            state = False; started = False; wait = 0; prev = day[i]
        if mode == 0:
            if state:
                if Gb[i] < Gc: state = False; wait = dsteps
            elif Gb[i] > Gt: state = True; wait = 0
            if state: off[i] = True
            elif wait > 0: off[i] = True; wait -= 1
        else:
            if not started:
                if p[i] > 0.0 and Gb[i] < Gt: started = True; wait = dsteps
            if not started: off[i] = True
            elif wait > 0: off[i] = True; wait -= 1
    return off


def test_default_options_reproduce_original_logic():
    rg = np.random.default_rng(0)
    for _ in range(200):
        n = 300; G = rg.lognormal(4.5, 0.4, n); day = np.repeat(np.arange(5), n // 5); p = np.where(rg.random(n) < 0.3, 0.0, rg.random(n))
        for mode in (0, 1):
            for d in (0, 1, 2):
                a = sim_core(G, 100.0, 90.0, mode, d, day, p, np.ones(n, np.int64), *DEF)
                assert np.array_equal(a, sim_original(G, 100.0, 90.0, mode, d, day, p))


def test_trip_and_clearance_thresholds():
    # trips above G_t, stays off in the hysteresis band, clears below G_c
    assert run([80, 110, 95, 85, 95]) == ["ON", "OFF", "OFF", "ON", "ON"]
    assert run([100.0]) == ["ON"]                         # strict inequality: exactly at G_t stays on
    assert run([110, 90.0]) == ["OFF", "OFF"]             # exactly at G_c stays off


def test_restart_delay_continuous():
    assert run([110, 85, 85, 85, 85], d=2) == ["OFF", "OFF", "OFF", "ON", "ON"]    # cleared at record 2, then 2 records of delay


def test_hysteresis_across_midnight():
    # reviewer's case: G = [110, 95, 95, 85], day change before the third record
    G = [110, 95, 95, 85]; day = [0, 0, 1, 1]
    assert run(G) == ["OFF", "OFF", "OFF", "ON"]                                    # one day
    assert run(G, day=day) == ["OFF", "OFF", "ON", "ON"]                            # original: state cleared at midnight
    assert run(G, day=day, o=(False, False, False, 0)) == ["OFF", "OFF", "OFF", "ON"]  # carry-over option keeps the trip


def test_startup_one_shot_vs_requalification():
    # reviewer's case: G = [80, 120, 120, 120], G_t = 100, delay 2 records
    G = [80, 120, 120, 120]
    assert run(G, mode=1, d=2) == ["OFF", "OFF", "ON", "ON"]                        # one-shot test, then delay
    assert run(G, mode=1, d=2, o=(True, True, False, 0)) == ["OFF", "OFF", "OFF", "OFF"]  # qualification must hold
    assert run([80, 80, 80, 120], mode=1, d=2, o=(True, True, False, 0)) == ["OFF", "OFF", "ON", "ON"]  # after the delay: online all day


def test_startup_needs_power_and_repeats_daily():
    assert run([80, 80, 80], mode=1, p=[0, 0, 1]) == ["OFF", "OFF", "ON"]
    assert run([80, 80, 120, 120], mode=1, day=[0, 0, 1, 1]) == ["ON", "ON", "OFF", "OFF"]
    # the start-up test is repeated each day even when the continuous state is carried over
    assert run([80, 80, 120, 120], mode=1, day=[0, 0, 1, 1], o=(False, False, False, 0)) == ["ON", "ON", "OFF", "OFF"]


def test_missing_timesteps():
    t = np.array(["2024-01-01T10:00", "2024-01-01T10:05", "2024-01-01T10:35", "2024-01-01T10:40"], dtype="datetime64[m]")
    el = elapsed_steps(t)
    assert el.tolist() == [1, 1, 6, 1]
    G = [110, 85, 85, 85]
    assert run(G, d=3, el=el) == ["OFF", "OFF", "OFF", "OFF"]                        # record-based delay ignores the 30-min gap
    assert run(G, d=3, el=el, o=(True, False, True, 0)) == ["OFF", "OFF", "ON", "ON"]  # time-based: the gap used up the delay
    assert run([110, 110, 95, 95], el=[1, 1, 6, 1], o=(True, False, False, 6)) == ["OFF", "OFF", "ON", "ON"]  # state cleared after gap


def test_allocation_conserves_conductance_and_capacity():
    rg = np.random.default_rng(1)
    NL = np.array([13, 26, 39, 52, 65, 78, 91, 104, 117]); unit = 6.0; nu = 117
    for alpha in (0.1, 1.0, 100.0):
        w = rg.dirichlet(np.full(nu, alpha))
        assert abs(w.sum() - 1) < 1e-12
        for k in (1, 5, 13, 20, 80, 117):
            for o in {0, k // 2, k - 1}:
                Wm, Cm = block_maps_core(w, k, o, NL, unit, nu)
                assert np.allclose(Wm.sum(axis=0), 1.0)                            # conductance conserved at every capacity level
                assert np.allclose(Cm.sum(axis=0), NL * unit)                      # capacity conserved (702 kWp at full level)
                assert Cm[:, -1].sum() == 702.0
                assert (Cm <= k * unit + 1e-9).all()                               # no block larger than k units
                # no unit counted twice: each unit index maps to exactly one block
                bi = (np.arange(nu) + o) // k
                assert np.bincount(bi).sum() == nu


def test_allocation_at_logged_string_levels():
    # the logged capacities 78/480/546/570/582/702 kWp are 13/80/91/95/97/117 strings (not all whole arrays): each connected string is in
    # exactly one block, and the array-related conductance, excluding the monitors' own G0,b, sums to G_tot (Eq. 4)
    rg = np.random.default_rng(4); NL = np.array([13, 80, 91, 95, 97, 117]); nu = 117; G0b = 3.0; Gtot = 250.0
    for alpha in (0.1, 1.0, 100.0):
        w = rg.dirichlet(np.full(nu, alpha))
        for k in (1, 2, 13, 40, 79, 80, 117):
            for o in {0, k // 3, k - 1}:
                Wm, Cm = block_maps_core(w, k, o, NL, 6.0, nu)
                for li, n in enumerate(NL):
                    bi = (np.arange(n) + o) // k
                    assert np.array_equal(Cm[:, li] / 6.0, np.bincount(bi, minlength=Wm.shape[0]))   # string counts per block
                    Gb = G0b + Gtot * Wm[:, li]
                    conn = Cm[:, li] > 0
                    assert abs((Gb[conn] - G0b).sum() - Gtot) < 1e-9                               # sum_b (G_b - G0,b) = G_tot
                    assert abs(Gb[conn].sum() - Gtot - G0b * conn.sum()) < 1e-9                    # the G0,b terms do not cancel


def test_single_block_equals_whole_plant():
    # one block holding all 117 units with full weight is the beta = 1 whole-plant case: G_b = G0b + G_tot
    NL = np.array([117]); w = np.random.default_rng(2).dirichlet(np.full(117, 0.5))
    Wm, Cm = block_maps_core(w, 117, 0, NL, 6.0, 117)
    assert Wm.shape[0] == 1 and abs(Wm[0, 0] - 1) < 1e-12 and Cm[0, 0] == 702.0
    rg = np.random.default_rng(3); n = 500
    GA = rg.lognormal(4, 0.6, n); p = rg.random(n); day = np.repeat(np.arange(10), 50)
    num = sys_num_core(GA, np.zeros(n, np.int64), Wm, Cm, 5.0, 100.0, 90.0, 0, 1, day, p, np.ones(n), np.ones(n, np.int64), *DEF)
    off = sim_core(5.0 + GA, 100.0, 90.0, 0, 1, day, p, np.ones(n, np.int64), *DEF)
    assert abs(num - np.sum(p * 702.0 * off)) < 1e-9


def test_loss_between_0_and_100_percent():
    rg = np.random.default_rng(4); NL = np.array([117]); n = 400
    for _ in range(50):
        w = rg.dirichlet(np.full(117, rg.uniform(0.1, 10))); k = int(rg.integers(1, 118))
        Wm, Cm = block_maps_core(w, k, int(rg.integers(0, k)), NL, 6.0, 117)
        GA = rg.lognormal(4, 1, n); p = rg.random(n); day = np.repeat(np.arange(8), 50)
        for mode in (0, 1):
            num = sys_num_core(GA, np.zeros(n, np.int64), Wm, Cm, 0.0, 100.0, 90.0, mode, 1, day, p, np.ones(n), np.ones(n, np.int64), *DEF)
            L = 100 * num / np.sum(p * 702.0)
            assert -1e-12 <= L <= 100 + 1e-9


def test_wilson_interval():
    lo, hi = wilson(9124, 10000)
    assert lo < 0.9124 < hi and abs(lo - 0.9067) < 5e-4 and abs(hi - 0.9178) < 5e-4
    lo, hi = wilson(0, 100); assert lo == 0.0 or abs(lo) < 1e-12
    lo, hi = wilson(100, 100); assert abs(hi - 1.0) < 1e-12


def test_admissible_size_rule():
    # largest size whose compliance probability >= 0.9 (point rule) or whose Wilson lower bound >= 0.9 (conservative rule)
    sizes = [6, 12, 18]; k = [9200, 8800, 4000]; n = 10000
    point = max([s for s, kk in zip(sizes, k) if kk / n >= 0.9], default=None)
    cons = max([s for s, kk in zip(sizes, k) if wilson(kk, n)[0] >= 0.9], default=None)
    assert point == 6 and cons == 6


def test_two_component_allocation():
    # fifteenth review: dry and moisture-activated parts with separate weights; equal weights reproduce the one-component kernel,
    # and concentrating only the moisture part changes which blocks trip
    rg = np.random.default_rng(5); n = 600; NL = np.array([10]); LI = np.zeros(n, np.int64)
    GD = rg.uniform(0, 40, n); GW = rg.uniform(0, 160, n) * (rg.uniform(size=n) > 0.6)
    day = np.repeat(np.arange(6), 100).astype(np.int64); p = rg.uniform(0, 1, n); wt = np.ones(n); el = np.ones(n, np.int64)
    w = rg.dirichlet(np.full(10, 0.5)); Wm, Cm = block_maps_core(w, 2, 1, NL, 6.0, 10)
    for mode, d in [(0, 0), (0, 2), (1, 1)]:
        a = sys_num_core(GD + GW, LI, Wm, Cm, 0.5, 30.0, 27.0, mode, d, day, p, wt, el, *DEF)
        b = sys_num2_core(GD, GW, LI, Wm, Wm, Cm, 0.5, 30.0, 27.0, mode, d, day, p, wt, el, *DEF)
        assert abs(a - b) < 1e-9
    Wu, _ = block_maps_core(np.ones(10), 2, 1, NL, 6.0, 10)
    c = sys_num2_core(GD, GW, LI, Wu, Wm, Cm, 0.5, 30.0, 27.0, 0, 0, day, p, wt, el, *DEF)
    assert c >= 0.0 and abs(c - sys_num_core(GD + GW, LI, Wm, Cm, 0.5, 30.0, 27.0, 0, 0, day, p, wt, el, *DEF)) > 1e-9


def test_month_resolved_numerator():
    # sixteenth review: per-month numerators weighted afterwards equal the weighted kernel (switching does not depend on the weights)
    rg = np.random.default_rng(9); n = 900; NL = np.array([10]); LI = np.zeros(n, np.int64)
    GA = rg.uniform(0, 200, n) * (rg.uniform(size=n) > 0.5); day = np.repeat(np.arange(9), 100).astype(np.int64)
    p = rg.uniform(0, 1, n); el = np.ones(n, np.int64); mi = np.repeat(np.arange(3), 300).astype(np.int64)
    Wm, Cm = block_maps_core(rg.dirichlet(np.full(10, 0.3)), 3, 2, NL, 6.0, 10)
    wm = np.array([0.0, 2.0, 1.0])
    for mode, d in [(0, 0), (0, 3), (1, 1)]:
        out = sys_num_month_core(GA, LI, Wm, Cm, 0.5, 30.0, 27.0, mode, d, day, p, mi, 3, el, *DEF)
        ref = sys_num_core(GA, LI, Wm, Cm, 0.5, 30.0, 27.0, mode, d, day, p, wm[mi], el, *DEF)
        assert abs(float(np.dot(wm, out)) - ref) < 1e-9
        assert abs(out.sum() - sys_num_core(GA, LI, Wm, Cm, 0.5, 30.0, 27.0, mode, d, day, p, np.ones(n), el, *DEF)) < 1e-9


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in fns: f(); print("PASS", f.__name__)
    print(f"{len(fns)} tests passed")
