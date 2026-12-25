"""Record one PID slew step by step, to see what the controller does at every decision (no inertia breakage).

What it does
- Runs the tuned PID (newest 5-slew gains) once, from rest, on one slew:
  30 deg about the diagonal axis [1,1,1]/sqrt3 by default (the PID's own 30 deg tuning slew).
- Uses the same loop and control law as pid/pid_sim.py run_sim (copied here only so each part of the
  push can be recorded; pid_sim.py is not changed).
- At every decision (every 0.0875 s) it records: the time, the pointing error, the spin rate
  (total and per axis), the push about the slew axis, the 3 pushes (-1 to 1, for x y z), the error
  angle on each axis, and the 3 parts of the push on each axis, before it is capped at -1 / +1:
  the error part (-k1*error), the spin part (-k2*spin) and the running-total part (-ki*running total).
- Prints the first 10 decisions, then one line every 0.5 s, plus milestones: the fastest spin,
  when braking starts (the push about the slew axis turns against the spin), when the error enters
  0.25 deg and stays, the overshoot, and the final error.

Input:  the newest results/*_tune_pid_gains_5slew/pid_gains.npy (run tune_pid_gains_5slew.py first)
Output (results/<time stamp>_trace_pid_one_slew/)
- trace.csv: one row per decision (the full run)
- log.txt: the summary it prints

Run from the simulation/ folder:  .venv/bin/python scripts/trace_pid_one_slew.py [angle in deg]   (a few seconds)
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from common.envs.ADCS_gym_cont import AttitudeControlEnv

ANGLE = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0 # --- slew angle (deg); 30 unless given on the command line
AXIS = np.array([1, 1, 1]) / np.sqrt(3) # --- the diagonal axis, like the PID's tuning slews

# --- where things are
ROOT = Path(__file__).resolve().parents[1] # --- the simulation/ folder (this file is in simulation/scripts/)
GAINS = sorted(ROOT.glob("results/*_tune_pid_gains_5slew/pid_gains.npy"))[-1] # --- newest tuned PID gains (folders sort by time stamp)

# --- this run's own results folder, time-stamped
OUT = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_trace_pid_one_slew"
OUT.mkdir(parents=True)

# --- save everything this script prints into its results folder too (not just the terminal)
class Tee:
    def __init__(self, path): self.file, self.term = open(path, "w"), sys.stdout
    def write(self, text): self.term.write(text); self.file.write(text)
    def flush(self): self.term.flush(); self.file.flush()
sys.stdout = Tee(OUT / "log.txt")

k1, k2, ki = np.load(GAINS)
env = AttitudeControlEnv(torque_scale=0.5, steps=500)
duty = env.frameskip_num + 1 # --- 21; torque for 1 integration step, then coast for 20 (same as pid_sim.py)
dt = duty * env.h # --- 0.0875 s between decisions
scale = duty / env.torque_scale # --- torque (Nm) -> push (-1 to 1), same as pid_sim.py: action = torque_cmd*21/0.5

# --- one run, recording every decision (same loop as run_sim in pid/pid_sim.py)
a = np.deg2rad(ANGLE)
obs = env.reset(np.append(AXIS * np.sin(a / 2), np.cos(a / 2))) # --- start 30 deg off, at rest
z = np.zeros(3) # --- running total of the error (the integral)
rows, done, n = [], False, 0
while not done:
    theta = 2 * obs[1:4] * np.sign(obs[0]) # --- error angle per axis (rad), same as pid_sim.py
    omega = obs[8:11] # --- spin per axis (rad/s)
    err = np.rad2deg(2 * np.arccos(min(abs(obs[0]), 1.0))) # --- pointing error (deg)
    p_part, d_part, i_part = -k1 * theta * scale, -k2 * omega * scale, -ki * z * scale # --- the 3 parts of the push, in push units
    action = np.clip(p_part + d_part + i_part, -1, 1) # --- = clip(torque_cmd*21/0.5, -1, 1) in pid_sim.py
    w = np.rad2deg(omega) # --- spin per axis x y z (deg/s)
    rows.append([n * dt, err, np.linalg.norm(w), w @ AXIS, action @ AXIS, *w, *action,
                 *p_part, *d_part, *i_part, *np.rad2deg(theta), np.rad2deg(theta @ AXIS)]) # --- @ AXIS = about the slew axis
    obs, _, done, _ = env.step(action) # --- push for 1/240 s, then coast for 20/240 s
    z = z + theta * dt # --- add this decision's error to the running total
    n += 1
r = np.array(rows)
np.savetxt(OUT / "trace.csv", r, delimiter=",", header="t_s,error_deg,spin_deg_per_s,spin_about_slew_axis_deg_per_s,push_about_slew_axis,spin_x,spin_y,spin_z,action_x,action_y,action_z,error_part_x,error_part_y,error_part_z,spin_part_x,spin_part_y,spin_part_z,total_part_x,total_part_y,total_part_z,error_x_deg,error_y_deg,error_z_deg,error_about_slew_axis_deg", comments="")

# --- summary
spun = np.linalg.norm(env.omega) > env.max_ang_velo
change = np.diff(r[:, 1], prepend=r[0, 1]) # --- error change since the last decision (deg)
fmt = lambda i: (f"{r[i,0]:6.2f} s | error {r[i,1]:8.4f} deg | change {change[i]:+8.4f} deg | spin {r[i,2]:6.3f} deg/s "
                 f"(about slew axis {r[i,3]:+6.3f}; x {r[i,5]:+6.3f} y {r[i,6]:+6.3f} z {r[i,7]:+6.3f}) | "
                 f"x: error part {r[i,11]:+.3f} + spin part {r[i,14]:+.3f} + total part {r[i,17]:+.5f} | "
                 f"actions x {r[i,8]:+.3f} y {r[i,9]:+.3f} z {r[i,10]:+.3f}") # --- the x axis as the example; csv has all 3
print(f"PID, {ANGLE:.0f} deg about [1,1,1]/sqrt3, from rest; gains from {GAINS.parent.name}; {len(r)} decisions; spun out: {bool(spun)}")
print(f"  k1 {np.round(k1, 4)}  k2 {np.round(k2, 4)}  ki {np.round(ki, 7)}\n")
print("first 10 decisions:")
for i in range(10): print("  " + fmt(i))
print("\nevery 0.5 s:")
for i in range(0, len(r), round(0.5 / dt)):
    if r[i, 0] <= 20: print("  " + fmt(i)) # --- after ~20 s nothing much changes any more
print("  " + fmt(len(r) - 1) + "   (last decision)")

i_fast = int(r[:, 2].argmax())
# --- braking starts: the first decision where the push about the slew axis works against the spin about it
flip = next((i for i in range(1, len(r)) if r[i, 4] * r[i, 3] < 0), None)
out = np.flatnonzero(r[:, 1] > 0.25)
i_band = out[-1] + 1 if len(out) and out[-1] < len(r) - 1 else None
i_past = np.flatnonzero(r[:, 23] < 0) # --- error about the slew axis below 0 = gone past the target
full = np.abs(r[:, 8:11]).max(1) > 0.999 # --- decisions where some push hit the -1 / +1 limit
print("\nmilestones:")
print(f"  fastest spin: {r[i_fast,2]:.3f} deg/s at {r[i_fast,0]:.2f} s (error {r[i_fast,1]:.2f} deg)")
if flip is not None: print(f"  braking starts: {r[flip,0]:.2f} s (error {r[flip,1]:.2f} deg, spin {r[flip,2]:.2f} deg/s)")
if i_band is not None: print(f"  enters 0.25 deg and stays: {r[i_band,0]:.2f} s")
if len(i_past): print(f"  first goes past the target: {r[i_past[0],0]:.2f} s; overshoot {-r[:,23].min():.4f} deg at {r[r[:,23].argmin(),0]:.2f} s")
print(f"  biggest one-decision drop in error: {-change.min():.3f} deg at {r[change.argmin(),0]:.2f} s")
print(f"  smallest error: {r[:,1].min():.4f} deg at {r[r[:,1].argmin(),0]:.2f} s")
print(f"  decisions at full push (some |action| = 1): {int(full.sum())}" + (f", all before {r[full,0].max():.2f} s" if full.any() else ""))
print(f"  final error {r[-1,1]:.4f} deg, spin {r[-1,2]:.1e} deg/s; at the end on x: error part {r[-1,11]:+.5f}, spin part {r[-1,14]:+.1e}, total part {r[-1,17]:+.5f}")
print(f"saved {OUT}")
