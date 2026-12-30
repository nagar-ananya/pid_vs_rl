"""TD3's peak error slew by slew: how often, how far and when it turns away from the target (no breakage).

Why: check_peak_error_pid_td3.py showed the PID never gets further from the target than where it
started, but TD3 sometimes does. This records it for every slew, to count and describe it.
(The PID's rise is 0 in all 900 slews, so it is not run here.)

What it does
- Runs TD3 on all 900 slews of the by-angle comparison (9 angles x the same 100 axes) and records,
  for each slew: the peak error, the rise above the starting error, and when the peak happened.
- Prints: the rise on the spun-out slews, how many other slews rose by more than
  0.0001 / 0.25 / 1 / 5 deg (per angle), the median and largest rise, when the peaks happen,
  the median peak error per angle, and the y component of the axes with a rise above 1 deg.

Input:  the newest results/*_compare_pid_td3_by_angle/compare_by_angle.npz (for the angles, axes and spin-outs)
Output (results/<time stamp>_check_peak_error_td3_per_slew/)
- peak_td3.npz: peak, excess (rise above the start) and t_peak, each of shape (9 angles, 100 axes)
- log.txt: the summary it prints

Run from the simulation/ folder:  .venv/bin/python scripts/check_peak_error_td3_per_slew.py   (~4 min)
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from common.envs.ADCS_gym_cont import AttitudeControlEnv
from rl.td3 import TD3, device

# --- where things are
ROOT = Path(__file__).resolve().parents[1] # --- the simulation/ folder (this file is in simulation/scripts/)
MODEL = ROOT / "rl/trained_models/td3_10000ep_spinfix_buf5e5/best_actor.dat" # --- the Phase 0 TD3 actor (the buf5e5 run's best validation model; until 2026-12-29 this was the pre-fix model)
DATA = sorted(ROOT.glob("results/*_compare_pid_td3_by_angle/compare_by_angle.npz"))[-1] # --- newest by-angle run

# --- this run's own results folder, time-stamped
OUT = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_check_peak_error_td3_per_slew"
OUT.mkdir(parents=True)

# --- save everything this script prints into its results folder too (not just the terminal)
class Tee:
    def __init__(self, path): self.file, self.term = open(path, "w"), sys.stdout
    def write(self, text): self.term.write(text); self.file.write(text)
    def flush(self): self.term.flush(); self.file.flush()
sys.stdout = Tee(OUT / "log.txt")

d = np.load(DATA)
policy = TD3(3e-4, 11, 3, 1.0); policy.actor.load_state_dict(torch.load(MODEL, map_location=device))
env = AttitudeControlEnv(torque_scale=0.5, steps=500)

# --- run every slew; keep the peak error, its rise above the start, and when it happened
peak = np.zeros((9, 100)); excess = np.zeros((9, 100)); t_peak = np.zeros((9, 100))
for i, ang in enumerate(d["angles"]):
    a = np.deg2rad(ang)
    for j, axis in enumerate(d["axes"]):
        obs = env.reset(np.append(axis*np.sin(a/2), np.cos(a/2))); done = False; err = []
        while not done:
            err.append(2*np.arccos(min(abs(obs[0]), 1.0))); obs, _, done, _ = env.step(policy.select_action(obs).clip(-1, 1))
        err = np.rad2deg(np.array(err)); peak[i, j] = err.max(); excess[i, j] = err.max() - err[0]; t_peak[i, j] = err.argmax() * 21/240
np.savez(OUT / "peak_td3.npz", peak=peak, excess=excess, t_peak=t_peak)

# --- summary
sp = d["TD3_spun"].astype(bool) # --- the slews that spun out
print(f"axes and spin-outs from {DATA.parent.name}")
print("spun-out slews: excess", np.round(excess[sp], 2).tolist())
ok = ~sp
for thr in (0.0001, 0.25, 1, 5):
    m = (excess > thr) & ok
    print(f"non-spun slews with peak > start by more than {thr} deg: {m.sum()}/895 ; per angle {m.sum(1).tolist()}")
m = (excess > 0.0001) & ok
print("non-spun, among those: excess median %.2f max %.2f deg; time of peak median %.2f s" % (np.median(excess[m]), excess[m].max(), np.median(t_peak[m])))
print("peak-error medians per angle (non-spun):", [round(float(np.median(peak[i][ok[i]])), 1) for i in range(9)])
yy = np.abs(d["axes"][:, 1]); print("|y| of axes with excess > 1 deg:", np.round(np.sort(yy[((excess > 1) & ok).any(0)]), 2).tolist())
print(f"saved {OUT}")
