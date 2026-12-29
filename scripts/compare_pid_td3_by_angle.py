"""Compare the PID and the trained TD3 agent slew angle by slew angle (no inertia breakage).

What it does
- Angles 30, 45, ..., 150 deg (9 angles). At every angle, the same 100 random axes (seed 0), so
  the angle is the only thing that changes from row to row, and both controllers get identical
  starts (all from rest): 900 slews per controller, 1,800 runs in all.
- PID: through pid_sim.run_sim (its 90 deg start is a module global, swapped for each trial;
  pid_sim.py itself is not edited), with the newest tuned gains from results/.
- TD3: the trained actor (the best model on the validation slews) in the same simulator, recording the same quantities at
  the same moments as run_sim.
- Both are scored by one metric function (checked against run_sim's own settling time and
  overshoot): final error, settling time to 0.25 deg, overshoot along the starting axis,
  RMS torque, spin-out, success.

Input:  the newest results/*_tune_pid_gains_5slew/pid_gains.npy (run tune_pid_gains_5slew.py first)
Output (results/<time stamp>_compare_pid_td3_by_angle/)
- compare_by_angle.npz: every metric for every slew, arrays of shape (9 angles, 100 axes),
  named like PID_final, TD3_ts; plus the angles and the 100 axes. make_tables_by_angle.py reads it.
- log.txt: progress.

Run from the simulation/ folder:  .venv/bin/python scripts/compare_pid_td3_by_angle.py   (~7 min)
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import pid.pid_sim as ps
from common.envs.ADCS_gym_cont import AttitudeControlEnv
from rl.td3 import TD3, device

# --- where things are
ROOT = Path(__file__).resolve().parents[1] # --- the simulation/ folder (this file is in simulation/scripts/)
MODEL = ROOT / "rl/trained_models/td3_10000ep_spinfix_buf5e5/best_actor.dat" # --- the trained TD3 actor: the best model on the validation slews (decided 2026-12-29), from the Phase 0 rerun with the spin warning
GAINS = sorted(ROOT.glob("results/*_tune_pid_gains_5slew/pid_gains.npy"))[-1] # --- newest tuned PID gains (folders sort by time stamp)
ANGLES = list(range(30, 151, 15)) # --- 30, 45, ..., 150 deg
N_AXES = 100

# --- this run's own results folder, time-stamped
OUT = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_compare_pid_td3_by_angle"
OUT.mkdir(parents=True)

# --- save everything this script prints into its results folder too (not just the terminal)
class Tee:
    def __init__(self, path): self.file, self.term = open(path, "w"), sys.stdout
    def write(self, text): self.term.write(text); self.file.write(text)
    def flush(self): self.term.flush(); self.file.flush()
sys.stdout = Tee(OUT / "log.txt")

k1, k2, ki = np.load(GAINS)
print(f"PID gains from {GAINS.parent.name}")
policy = TD3(3e-4, 11, 3, 1.0)
policy.actor.load_state_dict(torch.load(MODEL, map_location=device))
tenv = AttitudeControlEnv(torque_scale=0.5, steps=500) # --- TD3's own copy of the simulator
t_grid = ps.t # --- time of each control step (0.0875 s apart, 500 steps)

# --- the 100 random axes (uniform over the sphere), used at every angle
rng = np.random.default_rng(0)
axes = []
for _ in range(N_AXES):
    phi, cos_t = rng.uniform(0, 2 * np.pi), rng.uniform(-1, 1)
    sin_t = np.sqrt(1 - cos_t ** 2)
    axes.append(np.array([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t]))


def pid_trial(q0, axis):
    # --- one PID run from starting quaternion q0 (swaps run_sim's 90 deg start for this one)
    ps.theta0, ps.theta0_axis = q0, axis
    err, theta, _, torque, _, ts, os_, _ = ps.run_sim(k1, k2, ki)
    spun = bool(np.linalg.norm(ps.env.omega) > ps.env.max_ang_velo)
    return (err, theta, torque, spun), ts, os_


def td3_trial(q0):
    # --- one TD3 run from starting quaternion q0; records the same things as run_sim
    obs = tenv.reset(q0.copy())
    err, theta, torque = [], [], []
    done = False
    while not done:
        err.append(2 * np.arccos(min(abs(obs[0]), 1.0))) # --- total pointing error (rad)
        theta.append(2 * obs[1:4] * np.sign(obs[0])) # --- error per axis (rad)
        action = policy.select_action(obs).clip(-1, 1)
        torque.append(action * tenv.torque_scale) # --- the torque the env applies (N*m)
        obs, _, done, _ = tenv.step(action)
    spun = bool(np.linalg.norm(tenv.omega) > tenv.max_ang_velo)
    return np.array(err), np.array(theta), np.array(torque), spun


def metrics(err, theta, torque, spun, axis):
    # --- the shared metric code: the same function scores both controllers
    band = np.deg2rad(0.25)
    outside = np.flatnonzero(err > band)
    if spun or (len(outside) and outside[-1] == len(err) - 1): # --- spun out, or still outside the band at the end
        ts = np.inf
    else:
        ts = t_grid[outside[-1] + 1] if len(outside) else 0.0 # --- the step after the last time it was outside
    final = np.rad2deg(err[-1])
    return dict(final=final, ts=ts, os=max(0.0, -np.rad2deg((theta @ axis).min())),
                rms=np.sqrt(np.mean(torque ** 2)), spun=spun, ok=(not spun) and final <= 0.25)


# --- run both controllers on every (angle, axis) and store each metric in a (9, 100) array
keys = ["final", "ts", "os", "rms", "spun", "ok"]
res = {c: {k: np.zeros((len(ANGLES), N_AXES)) for k in keys} for c in ("PID", "TD3")}
t_start = time.time()
for a_i, ang in enumerate(ANGLES):
    angle = np.deg2rad(ang)
    for x_i, axis in enumerate(axes):
        q0 = np.append(axis * np.sin(angle / 2), np.cos(angle / 2)) # --- axis-angle -> quaternion [q1, q2, q3, q4]
        run, ts, os_ = pid_trial(q0, axis)
        m = metrics(*run, axis)
        assert m["ts"] == ts and np.isclose(m["os"], os_), "shared metric code disagrees with run_sim"
        for k in keys:
            res["PID"][k][a_i, x_i] = m[k]
        m = metrics(*td3_trial(q0), axis)
        for k in keys:
            res["TD3"][k][a_i, x_i] = m[k]
    print(f"{ang:3d} deg done ({time.time() - t_start:.0f} s)", flush=True)

np.savez(OUT / "compare_by_angle.npz", angles=ANGLES, axes=np.array(axes),
         **{f"{c}_{k}": res[c][k] for c in res for k in keys})
print(f"saved {OUT}; {len(ANGLES) * N_AXES * 2} episodes in {time.time() - t_start:.0f} s")
