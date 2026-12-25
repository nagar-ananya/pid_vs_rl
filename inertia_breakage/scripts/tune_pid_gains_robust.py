"""Phase 2: tune ONE robust set of PID gains over 5 damaged satellites x the 5 tuning slews, split over 8 CPU cores.

A copy of scripts/tune_pid_gains_5slew.py (the Phase 0 tuning) with only these changes (inertia_breakage/planning/PLAN.md, 8.7):
- every gain set is scored on 5 satellites from the damage bank (Ixx kept 100, 88, 76, 64, 53%) x the 5 tuning slews = 25 runs;
  its cost is the average over the 25, and the limits must hold on all 25 (worst settling time, worst overshoot)
- the same 3 stages, grids and knobs; the grids are still built around the undamaged inertia (ps.i_sc is never changed:
  only ps.env is replaced by a damaged satellite)
- at the end, the robust gains and the Phase 0 gains are both scored on 50 validation satellites x the 5 slews
  (satellites never used in tuning), to show what the robustness bought
None of the 6 test cases is ever used here.

Check run (PLAN 8.11, check 6): with "check", it tunes on the undamaged satellite only, and must return the Phase 0 gains:
    .venv/bin/python inertia_breakage/scripts/tune_pid_gains_robust.py check

The original's description:
- Runs the same 3-stage grid search as pid_sim.valid_gain_finder() (the one pid.ipynb runs):
    coarse: 10 x 10 x 10 log-spaced gain sets (k1, k2: 0.1x-10x the baseline; ki: 0.0001x-10x)
    fine:    8 x 8 x 8 sets, 0.6x-1.8x the coarse winner
    finest:  8 x 8 x 8 sets, 0.8x-1.2x the fine winner
  Every gain set is run on all 5 tuning slews (30, 60, 90, 120, 150 deg). Its cost is the average
  over the 5; the settling-time / overshoot limits are checked on the worst slew.
- Same grids, same order and same rule as valid_gain_finder(), so it returns the same gains,
  just faster (~11 min on 8 cores instead of ~45 min on 1).
- NOTE: the grids are copied here from pid_sim.py. If you change the grids in pid_sim.py,
  change them here too.

Output (inertia_breakage/results/<time stamp>_tune_pid_gains_robust/, or ..._robust_check/)
- pid_gains_robust.npy: the robust gains [k1, k2, ki] (each a 3-vector, x y z)
- log.txt: each stage's winner, the final gains, the result on each of the 25 runs, the poles (undamaged satellite),
  and the validation comparison with the Phase 0 gains

Run from the simulation/ folder (about 70 min; 5x the runs of the Phase 0 tuning, which took 14 min):
    .venv/bin/python inertia_breakage/scripts/tune_pid_gains_robust.py
Run the Phase 0 re-tune first: the validation comparison uses the newest results/*_tune_pid_gains_5slew/pid_gains.npy.
"""
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SLEWS = [30, 60, 90, 120, 150] # --- the 5 tuning slews (pid_sim.run_sim knows each one)
BANK = np.load(Path(__file__).resolve().parents[1] / "data/damage_bank.npz") # --- the damage bank (make_damage_bank.py)
SATS = BANK["pid_tensors"] # --- the 5 tuning satellites: Ixx kept 100, 88, 76, 64, 53%
CHECK = len(sys.argv) > 1 and sys.argv[1] == "check"
if CHECK:
    SATS = [np.diag([0.872, 0.115, 0.797])] # --- check run: the undamaged satellite only (must give the Phase 0 gains)
VAL_SATS = BANK["val_tensors"][:50] # --- 50 validation satellites, never used in tuning (only for the comparison at the end)


def score(gains, sats=None):
    # --- one gain set on the satellites x the 5 slews: average cost, worst settling time, worst overshoot
    import pid.pid_sim as ps # --- imported here so every worker process gets its own simulator
    from breakage_env import BreakageEnv
    if sats is None:
        sats = SATS
    k1, k2, ki = gains
    ts, os_, cost = 0, 0, 0
    for I_sat in sats:
        ps.env = BreakageEnv(I_sat) # --- fly this satellite (replace env; never change ps.env.I in place: it is ps.i_sc)
        for slew in SLEWS:
            _, _, _, _, _, ts_s, os_s, cost_s = ps.run_sim(k1, k2, ki, slew)
            ts = max(ts, ts_s)
            os_ = max(os_, os_s)
            cost = cost + cost_s / (5 * len(sats))
    return ts, os_, cost


def score_val(gains):
    # --- the same score on the 50 validation satellites (for the comparison at the end)
    return score(gains, VAL_SATS)


def stage(pool, grids, need_requirements, limits):
    # --- run every gain set in the grid (in parallel) and pick the lowest cost
    # need_requirements: only accept sets that meet the limits on every slew (fine + finest stages)
    sets = [(a, b, c) for a in grids[0] for b in grids[1] for c in grids[2]]
    idx = [(i, j, k) for i in range(len(grids[0])) for j in range(len(grids[1])) for k in range(len(grids[2]))]
    res = pool.map(score, sets, chunksize=4)
    best, best_cost = None, np.inf
    for n, (ts, os_, cost) in enumerate(res):
        if cost < best_cost and (not need_requirements or (ts <= limits[0] and os_ <= limits[1])):
            best, best_cost = n, cost
    n_valid = sum(1 for ts, os_, _ in res if ts <= limits[0] and os_ <= limits[1]) # --- how many sets met the limits
    return best, sets, idx, res, n_valid


if __name__ == "__main__": # --- needed for multiprocessing: the worker processes skip this part
    # --- this run's own results folder, time-stamped
    ROOT = Path(__file__).resolve().parents[2] # --- the simulation/ folder (this file is in simulation/inertia_breakage/scripts/)
    OUT = ROOT / "inertia_breakage/results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_tune_pid_gains_robust{'_check' if CHECK else ''}"
    OUT.mkdir(parents=True)

    # --- save everything this script prints into its results folder too (not just the terminal)
    class Tee:
        def __init__(self, path): self.file, self.term = open(path, "w"), sys.stdout
        def write(self, text): self.term.write(text); self.file.write(text)
        def flush(self): self.term.flush(); self.file.flush()
    sys.stdout = Tee(OUT / "log.txt")

    import pid.pid_sim as ps
    print(f"tuning satellites: {len(SATS)}{' (check run: undamaged only)' if CHECK else ''}, Ixx kept {[round(100 * s[0][0] / 0.872, 1) for s in SATS]}%")
    limits = (ps.settling_time_limit, ps.overshoot_limit) # --- 30 s, 2 deg
    k1_0, k2_0, ki_0 = ps.eq_gains() # --- baseline gains from pole placement
    t0 = time.time()
    with Pool(8) as pool:
        # --- stage 1, coarse
        g = [np.geomspace(k1_0 / 10, k1_0 * 10, 10), np.geomspace(k2_0 / 10, k2_0 * 10, 10), np.geomspace(ki_0 / 10000, ki_0 * 10, 10)]
        b, sets, idx, res, nv = stage(pool, g, False, limits)
        winner = sets[b]
        print(f"coarse: winner index {idx[b]} of 0-9 | factors vs baseline k1 {winner[0][0]/k1_0[0]:.4f}, k2 {winner[1][0]/k2_0[0]:.4f}, ki {winner[2][0]/ki_0[0]:.6f} | worst ts {res[b][0]:.2f} s, worst os {res[b][1]:.3f}, cost {res[b][2]:.3f} | sets meeting requirements: {nv}/1000 | {time.time()-t0:.0f} s")

        # --- stages 2 and 3, fine and finest (zoom in around the last winner)
        for name, lo, hi in [("fine", 0.6, 1.8), ("finest", 0.8, 1.2)]:
            c = winner
            g = [np.linspace(c[0] * lo, c[0] * hi, 8), np.linspace(c[1] * lo, c[1] * hi, 8), np.linspace(c[2] * lo, c[2] * hi, 8)]
            b, sets, idx, res, nv = stage(pool, g, True, limits)
            if b is None:
                print(f"{name}: NO set met the requirements on every slew -> keeps the previous winner | {time.time()-t0:.0f} s")
                continue
            winner = sets[b]
            print(f"{name}: winner index {idx[b]} of 0-7 | factors vs baseline k1 {winner[0][0]/k1_0[0]:.4f}, k2 {winner[1][0]/k2_0[0]:.4f}, ki {winner[2][0]/ki_0[0]:.6f} | worst ts {res[b][0]:.2f} s, worst os {res[b][1]:.3f}, cost {res[b][2]:.3f} | sets meeting requirements: {nv}/512 | {time.time()-t0:.0f} s")

        # --- the comparison on the 50 validation satellites: the robust gains vs the Phase 0 gains
        P0 = sorted(ROOT.glob("results/*_tune_pid_gains_5slew/pid_gains.npy"))[-1] # --- newest Phase 0 gains
        k1_p0, k2_p0, ki_p0 = np.load(P0)
        val = pool.map(score_val, [tuple(winner), (k1_p0, k2_p0, ki_p0)])

    # --- save the tuned gains and show how they do on each tuning slew
    k1, k2, ki = winner
    print(f"\nFINAL gains: k1={k1} k2={k2} ki={ki}")
    np.save(OUT / "pid_gains_robust.npy", np.array([k1, k2, ki]))
    from breakage_env import BreakageEnv
    for s_i, I_sat in enumerate(SATS):
        ps.env = BreakageEnv(I_sat) # --- fly this satellite (replace env; never change ps.env.I in place)
        for slew in SLEWS:
            err, _, _, _, _, ts, os_, cost = ps.run_sim(k1, k2, ki, slew)
            print(f"  satellite {s_i} (Ixx kept {100 * I_sat[0][0] / 0.872:.1f}%), slew {slew}: final {np.rad2deg(err[-1]):.3f} deg, ts {ts:.2f} s, os {os_:.4f} deg, cost {cost:.3f}")
    for ax, inertia in enumerate(ps.i_sc):
        # --- textbook closed-loop poles: I s^3 + k2 s^2 + k1 s + ki = 0 (holds now that the simulator has eq. 9's 1/2; before that fix, the missing 1/2 doubled k1 and ki)
        print(f"  poles {'xyz'[ax]}: {np.round(np.sort(np.roots([inertia, k2[ax], k1[ax], ki[ax]]).real), 5)}")
    print(f"\nOn the 50 validation satellites x 5 slews (never used in tuning):")
    for name, (ts, os_, cost) in zip(["robust gains", f"Phase 0 gains ({P0.parent.name})"], val):
        print(f"  {name}: average cost {cost:.3f}, worst ts {ts:.2f} s, worst os {os_:.3f} deg")
    print(f"saved {OUT}")
