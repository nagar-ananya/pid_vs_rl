"""Tune the PID gains on the 5 tuning slews, split over 8 CPU cores.

What it does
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

Output (results/<time stamp>_tune_pid_gains_5slew/)
- pid_gains.npy: the tuned gains [k1, k2, ki] (each a 3-vector, x y z). The compare scripts load
  the newest one of these.
- log.txt: each stage's winner, the final gains, the result on each tuning slew, and the poles.

Run from the simulation/ folder:  .venv/bin/python scripts/tune_pid_gains_5slew.py
"""
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SLEWS = [30, 60, 90, 120, 150] # --- the 5 tuning slews (pid_sim.run_sim knows each one)


def score(gains):
    # --- one gain set on all 5 slews: average cost, worst settling time, worst overshoot (same as valid_gain_finder)
    import pid.pid_sim as ps # --- imported here so every worker process gets its own simulator
    k1, k2, ki = gains
    ts, os_, cost = 0, 0, 0
    for slew in SLEWS:
        _, _, _, _, _, ts_s, os_s, cost_s = ps.run_sim(k1, k2, ki, slew)
        ts = max(ts, ts_s)
        os_ = max(os_, os_s)
        cost = cost + cost_s / 5
    return ts, os_, cost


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
    ROOT = Path(__file__).resolve().parents[1] # --- the simulation/ folder (this file is in simulation/scripts/)
    OUT = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_tune_pid_gains_5slew"
    OUT.mkdir(parents=True)

    # --- save everything this script prints into its results folder too (not just the terminal)
    class Tee:
        def __init__(self, path): self.file, self.term = open(path, "w"), sys.stdout
        def write(self, text): self.term.write(text); self.file.write(text)
        def flush(self): self.term.flush(); self.file.flush()
    sys.stdout = Tee(OUT / "log.txt")

    import pid.pid_sim as ps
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

    # --- save the tuned gains and show how they do on each tuning slew
    k1, k2, ki = winner
    print(f"\nFINAL gains: k1={k1} k2={k2} ki={ki}")
    np.save(OUT / "pid_gains.npy", np.array([k1, k2, ki]))
    for slew in SLEWS:
        err, _, _, _, _, ts, os_, cost = ps.run_sim(k1, k2, ki, slew)
        print(f"  slew {slew}: final {np.rad2deg(err[-1]):.3f} deg, ts {ts:.2f} s, os {os_:.4f} deg, cost {cost:.3f}")
    for ax, inertia in enumerate(ps.i_sc):
        # --- textbook closed-loop poles: I s^3 + k2 s^2 + k1 s + ki = 0 (holds now that the simulator has eq. 9's 1/2; before that fix, the missing 1/2 doubled k1 and ki)
        print(f"  poles {'xyz'[ax]}: {np.round(np.sort(np.roots([inertia, k2[ax], k1[ax], ki[ax]]).real), 5)}")
    print(f"saved {OUT}")
