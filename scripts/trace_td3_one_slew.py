"""Record one TD3 slew step by step, to see what the agent does at every decision (no inertia breakage).

What it does
- Runs the trained TD3 agent (final model) once, from rest, on one slew:
  30 deg about the diagonal axis [1,1,1]/sqrt3 by default (the same as the PID's 30 deg tuning slew).
- At every decision (every 0.0875 s) it records: the time, the pointing error, the spin rate
  (total and per axis), the spin and the push about the slew axis, and the 3 actions the network
  picked (-1 to 1, for x y z).
- Prints the first 10 decisions, then one line every 0.5 s, plus milestones: the fastest spin,
  when braking starts (the push about the slew axis turns against the spin), when the error enters
  0.25 deg and stays, and the final error.

Output (results/<time stamp>_trace_td3_one_slew/)
- trace.csv: one row per decision (the full run)
- log.txt: the summary it prints

Run from the simulation/ folder:  .venv/bin/python scripts/trace_td3_one_slew.py [angle in deg]   (a few seconds)
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from common.envs.ADCS_gym_cont import AttitudeControlEnv
from rl.td3 import TD3, device

ANGLE = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0 # --- slew angle (deg); 30 unless given on the command line
AXIS = np.array([1, 1, 1]) / np.sqrt(3) # --- the diagonal axis, like the PID's tuning slews

# --- where things are
ROOT = Path(__file__).resolve().parents[1] # --- the simulation/ folder (this file is in simulation/scripts/)
MODEL = ROOT / "rl/trained_models/td3_10000ep/20200515_run3_cont.dat" # --- the trained TD3 actor (final model)

# --- this run's own results folder, time-stamped
OUT = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_trace_td3_one_slew"
OUT.mkdir(parents=True)

# --- save everything this script prints into its results folder too (not just the terminal)
class Tee:
    def __init__(self, path): self.file, self.term = open(path, "w"), sys.stdout
    def write(self, text): self.term.write(text); self.file.write(text)
    def flush(self): self.term.flush(); self.file.flush()
sys.stdout = Tee(OUT / "log.txt")

policy = TD3(3e-4, 11, 3, 1.0)
policy.actor.load_state_dict(torch.load(MODEL, map_location=device))
env = AttitudeControlEnv(torque_scale=0.5, steps=500)
dt = (env.frameskip_num + 1) * env.h # --- 0.0875 s between decisions

# --- one run, recording every decision
a = np.deg2rad(ANGLE)
obs = env.reset(np.append(AXIS * np.sin(a / 2), np.cos(a / 2))) # --- start 30 deg off, at rest
rows, done, n = [], False, 0
while not done:
    err = np.rad2deg(2 * np.arccos(min(abs(obs[0]), 1.0))) # --- pointing error (deg)
    spin = np.rad2deg(np.linalg.norm(obs[8:11])) # --- spin rate (deg/s)
    w = np.rad2deg(obs[8:11]) # --- spin per axis x y z (deg/s)
    along = w @ AXIS # --- spin about the slew axis (deg/s); negative = turning toward the target in this run
    action = policy.select_action(obs).clip(-1, 1) # --- the network's decision: 3 numbers, -1 to 1
    rows.append([n * dt, err, spin, along, action @ AXIS, *w, *action]) # --- action @ AXIS = the push about the slew axis
    obs, _, done, _ = env.step(action) # --- push for 1/240 s, then coast for 20/240 s
    n += 1
r = np.array(rows)
np.savetxt(OUT / "trace.csv", r, delimiter=",", header="t_s,error_deg,spin_deg_per_s,spin_about_slew_axis_deg_per_s,push_about_slew_axis,spin_x,spin_y,spin_z,action_x,action_y,action_z", comments="")

# --- summary
spun = np.linalg.norm(env.omega) > env.max_ang_velo
change = np.diff(r[:, 1], prepend=r[0, 1]) # --- error change since the last decision (deg)
fmt = lambda i: (f"{r[i,0]:6.2f} s | error {r[i,1]:8.4f} deg | change {change[i]:+8.4f} deg | spin {r[i,2]:6.3f} deg/s "
                 f"(about slew axis {r[i,3]:+6.3f}; x {r[i,5]:+6.3f} y {r[i,6]:+6.3f} z {r[i,7]:+6.3f}) | push about slew axis {r[i,4]:+.2f} | "
                 f"actions x {r[i,8]:+.2f} y {r[i,9]:+.2f} z {r[i,10]:+.2f}")
print(f"TD3, {ANGLE:.0f} deg about [1,1,1]/sqrt3, from rest; {len(r)} decisions; spun out: {bool(spun)}\n")
print("first 10 decisions:")
for i in range(10): print("  " + fmt(i))
print("\nevery 0.5 s:")
for i in range(0, len(r), round(0.5 / dt)):
    if r[i, 0] <= 12: print("  " + fmt(i)) # --- after ~12 s nothing changes any more
print("  " + fmt(len(r) - 1) + "   (last decision)")

i_fast = int(r[:, 2].argmax())
# --- braking starts: the first decision where the push about the slew axis works against the spin about it
flip = next((i for i in range(1, len(r)) if r[i, 4] * r[i, 3] < 0 and abs(r[i, 4]) > 0.1), None)
out = np.flatnonzero(r[:, 1] > 0.25)
i_band = out[-1] + 1 if len(out) and out[-1] < len(r) - 1 else None
print("\nmilestones:")
print(f"  fastest spin: {r[i_fast,2]:.3f} deg/s at {r[i_fast,0]:.2f} s (error {r[i_fast,1]:.2f} deg)")
if flip is not None: print(f"  braking starts: {r[flip,0]:.2f} s (error {r[flip,1]:.2f} deg, spin {r[flip,2]:.2f} deg/s)")
if i_band is not None: print(f"  enters 0.25 deg and stays: {r[i_band,0]:.2f} s")
print(f"  biggest one-decision drop in error: {-change.min():.3f} deg at {r[change.argmin(),0]:.2f} s")
print(f"  final error {r[-1,1]:.4f} deg, spin {r[-1,2]:.1e} deg/s, largest |action| at the end {np.abs(r[-1,8:11]).max():.1e}")
print(f"  decisions at full push (some |action| = 1): {int((np.abs(r[:, 8:11]).max(1) > 0.999).sum())}, all before {r[np.abs(r[:, 8:11]).max(1) > 0.999, 0].max():.2f} s")
print(f"saved {OUT}")
