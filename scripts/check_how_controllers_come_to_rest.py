"""Check how each controller comes to rest at the end of a slew (no inertia breakage).

Why: in the by-angle comparison, TD3's final error is 0.0997 deg in every slew, and the PID's grows
with the slew size. This script shows where that comes from.

What it does
- TD3, on 4 slews (30, 90, 150 deg and a second 90 deg axis):
    the final error vector (q_vec), spin rate and action at the end, when the error settles at
    ~0.1 deg, and the action the network outputs at the exact target (q = 0, w = 0).
    (If that action isn't zero, the target is not a resting point for TD3.)
- PID, on 3 slews (30, 90, 150 deg):
    the final error, the final angle along the starting axis (negative = past the target),
    the spin rate, and the integral push (ki*z) next to the proportional push (k1*theta).
    (If they cancel, the integral's leftover push is what holds the PID off the target.)
- The axes come from the by-angle results, so these are slews from that comparison.

Input:  the newest results/*_tune_pid_gains_5slew/pid_gains.npy and
        the newest results/*_compare_pid_td3_by_angle/compare_by_angle.npz
Output: results/<time stamp>_check_how_controllers_come_to_rest/log.txt

Run from the simulation/ folder:  .venv/bin/python scripts/check_how_controllers_come_to_rest.py   (a few seconds)
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import pid.pid_sim as ps
from common.envs.ADCS_gym_cont import AttitudeControlEnv
from rl.td3 import TD3, device

# --- where things are
ROOT = Path(__file__).resolve().parents[1] # --- the simulation/ folder (this file is in simulation/scripts/)
MODEL = ROOT / "rl/trained_models/td3_10000ep_spinfix_buf5e5/best_actor.dat" # --- the Phase 0 TD3 actor (the buf5e5 run's best validation model; until 2026-12-29 this was the pre-fix model)
GAINS = sorted(ROOT.glob("results/*_tune_pid_gains_5slew/pid_gains.npy"))[-1] # --- newest tuned PID gains
DATA = sorted(ROOT.glob("results/*_compare_pid_td3_by_angle/compare_by_angle.npz"))[-1] # --- newest by-angle run

# --- this run's own results folder, time-stamped
OUT = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_check_how_controllers_come_to_rest"
OUT.mkdir(parents=True)

# --- save everything this script prints into its results folder too (not just the terminal)
class Tee:
    def __init__(self, path): self.file, self.term = open(path, "w"), sys.stdout
    def write(self, text): self.term.write(text); self.file.write(text)
    def flush(self): self.term.flush(); self.file.flush()
sys.stdout = Tee(OUT / "log.txt")

k1, k2, ki = np.load(GAINS)
policy = TD3(3e-4, 11, 3, 1.0); policy.actor.load_state_dict(torch.load(MODEL, map_location=device))
env = AttitudeControlEnv(torque_scale=0.5, steps=500)
d = np.load(DATA)
print(f"gains from {GAINS.parent.name}; axes from {DATA.parent.name}")
print("TD3 final error, 6 decimals: min %.6f max %.6f" % (d["TD3_final"][~d["TD3_spun"].astype(bool)].min(), d["TD3_final"][~d["TD3_spun"].astype(bool)].max()))

# --- TD3: run 4 slews and look at the last step
for ang, ax_i in [(30, 0), (90, 1), (150, 2), (90, 7)]:
    axis = d["axes"][ax_i]; a = np.deg2rad(ang)
    obs = env.reset(np.append(axis*np.sin(a/2), np.cos(a/2))); done = False; log = []
    while not done:
        act = policy.select_action(obs).clip(-1, 1); log.append((obs.copy(), act)); obs, _, done, _ = env.step(act)
    o, act = log[-1]; e = [np.rad2deg(2*np.arccos(min(abs(x[0][0]), 1))) for x in log] # --- error (deg) at every step
    when = next(i for i in range(len(e)) if all(v < 0.1005 for v in e[i:])) * 21/240 # --- time from which it stays <= 0.1005 deg
    print(f"TD3 {ang:3d} deg axis {np.round(axis,2)}: final q_vec {np.round(o[1:4]*np.sign(o[0]), 6)} |w| {np.linalg.norm(o[8:11]):.1e} "
          f"|action| {np.abs(act).max():.1e} | err stays <=0.1005 deg from t={when:.1f} s; err at 20/30/43 s: {e[228]:.4f} {e[342]:.4f} {e[-1]:.4f}")
    # --- observation at the exact target: q4 = 1, everything else 0
    print(f"    TD3 action at the target exactly (q=0, w=0): {np.round(policy.select_action(np.array([1.,0,0,0,0,0,0,0,0,0,0])), 4)}")

# --- PID: run 3 slews through run_sim and look at the last step
for ang, ax_i in [(30, 0), (90, 1), (150, 2)]:
    axis = d["axes"][ax_i]; a = np.deg2rad(ang)
    ps.theta0, ps.theta0_axis = np.append(axis*np.sin(a/2), np.cos(a/2)), axis # --- swap run_sim's 90 deg start for this slew
    err, theta, om, tq, z, ts, os_, _ = ps.run_sim(k1, k2, ki)
    along = np.rad2deg(theta @ axis) # --- error along the starting axis (deg); negative = past the target
    print(f"PID {ang:3d} deg: final error {np.rad2deg(err[-1]):.4f} | final angle along start axis {along[-1]:+.4f} (negative = past the target) | "
          f"min along {along.min():+.4f} | |w| end {np.linalg.norm(om[-1]):.1e} | ki*z end {np.round(ki*z[-1],7)} vs k1*theta {np.round(k1*theta[-1],7)}")
