"""Check whether a controller ever gets further from the target than where it started (no breakage).

Why: both controllers start at their slew angle, so the peak error only differs from the starting
angle if the controller first turns AWAY from the target. This finds the largest such rise.

What it does
- Runs ONE controller (PID or TD3, given on the command line) on all 900 slews of the by-angle
  comparison (9 angles x the same 100 axes), and prints the largest (peak error - starting error)
  over all of them. 0 means it never turned away from the target.
- For TD3's slew-by-slew numbers, see check_peak_error_td3_per_slew.py.

Input:  the newest results/*_tune_pid_gains_5slew/pid_gains.npy and
        the newest results/*_compare_pid_td3_by_angle/compare_by_angle.npz (for the angles and axes)
Output: results/<time stamp>_check_peak_error_<PID or TD3>/log.txt

Run from the simulation/ folder (the two can run at the same time, ~4-7 min each):
    .venv/bin/python scripts/check_peak_error_pid_td3.py PID
    .venv/bin/python scripts/check_peak_error_pid_td3.py TD3
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import pid.pid_sim as ps
from common.envs.ADCS_gym_cont import AttitudeControlEnv
from rl.td3 import TD3, device

ctrl = sys.argv[1] # --- "PID" or "TD3"

# --- where things are
ROOT = Path(__file__).resolve().parents[1] # --- the simulation/ folder (this file is in simulation/scripts/)
MODEL = ROOT / "rl/trained_models/td3_10000ep_spinfix_buf5e5/best_actor.dat" # --- the Phase 0 TD3 actor (the buf5e5 run's best validation model; until 2026-12-29 this was the pre-fix model)
GAINS = sorted(ROOT.glob("results/*_tune_pid_gains_5slew/pid_gains.npy"))[-1] # --- newest tuned PID gains
DATA = sorted(ROOT.glob("results/*_compare_pid_td3_by_angle/compare_by_angle.npz"))[-1] # --- newest by-angle run

# --- this run's own results folder, time-stamped (the controller's name is in it, so PID and TD3 runs don't clash)
OUT = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_check_peak_error_{ctrl}"
OUT.mkdir(parents=True)

# --- save everything this script prints into its results folder too (not just the terminal)
class Tee:
    def __init__(self, path): self.file, self.term = open(path, "w"), sys.stdout
    def write(self, text): self.term.write(text); self.file.write(text)
    def flush(self): self.term.flush(); self.file.flush()
sys.stdout = Tee(OUT / "log.txt")

d = np.load(DATA)
k1, k2, ki = np.load(GAINS)
policy = TD3(3e-4, 11, 3, 1.0); policy.actor.load_state_dict(torch.load(MODEL, map_location=device))
env = AttitudeControlEnv(torque_scale=0.5, steps=500)
worst = 0.0 # --- largest (peak error - starting error) so far, in deg
for ang in d["angles"]:
    a = np.deg2rad(ang)
    for axis in d["axes"]:
        q0 = np.append(axis*np.sin(a/2), np.cos(a/2))
        if ctrl == "PID":
            ps.theta0, ps.theta0_axis = q0, axis # --- swap run_sim's 90 deg start for this slew
            err = ps.run_sim(k1, k2, ki)[0]
        else:
            obs = env.reset(q0.copy()); done = False; err = []
            while not done:
                err.append(2*np.arccos(min(abs(obs[0]), 1.0))); obs, _, done, _ = env.step(policy.select_action(obs).clip(-1, 1))
            err = np.array(err)
        worst = max(worst, np.rad2deg(err.max() - err[0]))
print(f"{ctrl}: largest (peak error - starting error) over 900 slews = {worst:.4f} deg")
