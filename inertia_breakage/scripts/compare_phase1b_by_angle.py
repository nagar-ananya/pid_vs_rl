"""Phase 1B (TD3 retrains, the PID re-programs its gains from a reaction-wheel test): the PID and a TD3 actor, slew angle by slew angle, on ONE satellite (0 = undamaged, 1-6 = the cases).

A copy of compare_phase1a_by_angle.py (2026-12-29) with one change: before flying, the PID re-programs its gains from a reaction-wheel test.
- Why: a real PID can't be told its new inertia (that would be cheating, as the mentor said), but it can measure how the satellite
  responds now. The wheels push, the gyro reads the spin, and the gains are scaled to match.
- The wheel test: from rest, one full push on each axis (one control step, 0.0875 s; 3 pushes in all). The spin it adds about that
  axis is compared with the undamaged satellite's response to the same push. ratio = spin now / spin before = how many times
  as easily that axis turns now (e.g. case 6: x 1.889, y 1.030, z 2.044).
- k1, k2 and ki are divided by the ratio, axis by axis: the Phase 0 gains are proportional to each axis's inertia (method log 3.4),
  so this puts the PID back at its tuned speed and damping. Satellite 0 (undamaged) gives ratio = 1 exactly: the Phase 0 PID.
- Checked in scratch (method log, Phase 1B): the ratios equal the true inertia ratios, and in case 6 at 90 deg the median settling
  went from 27.2 s (fixed gains) to 20.2 s (re-programmed), against 21.4 s undamaged.
- The ratio and the re-programmed gains are saved in compare_by_angle.npz (ratio, k1, k2, ki).
- TD3 is unchanged from Phase 1A: "after" = the model from train_td3_phase1b.py (the model_used in its summary.json).

compare_phase1a_by_angle.py is itself a copy of compare_phase2_by_angle.py (itself a copy of scripts/compare_pid_td3_by_angle.py, the Phase 0 comparison) with only these changes:
- PID = the Phase 0 gains (tuned on the undamaged satellite), never changed: a standard PID isn't updated after launch
- TD3 = the actor file given on the command line:
    "before": the Phase 0 model (rl/trained_models/td3_10000ep_spinfix_buf5e5/best_actor.dat), unchanged
    "after":  the model retrained on this case by train_td3_phase1b.py (the model_used in its summary.json)
- an actor with 11 inputs (Phase 0 and Phase 1 have no memory) flies the simulator directly; a 14 x K actor keeps its memory
- the label ("before" or "after") goes into the results folder's name
Everything else is the same: the satellite from the command line, the same 9 angles x 100 axes (seed 0) and the same metric code,
so every number lines up one-to-one with Phase 0. Check: satellite 0 with the Phase 0 model must give exactly the Phase 0 comparison.

Run from the simulation/ folder, once per satellite and model (about 7 min each):
    .venv/bin/python inertia_breakage/scripts/compare_phase1b_by_angle.py <0-6> <actor file> <before|after>
    e.g. .venv/bin/python inertia_breakage/scripts/compare_phase1b_by_angle.py 6 rl/trained_models/td3_10000ep_spinfix_buf5e5/best_actor.dat before
Output: inertia_breakage/results/<time stamp>_compare_phase1b_case<N>_<key>_<label>/compare_by_angle.npz (+ log.txt)

The Phase 2 script's description:
- the satellite is chosen on the command line: 0 = undamaged, 1-6 = the 6 test cases in inertia_breakage/planning/cases.json
- both controllers fly that satellite (breakage_env.py): the PID through pid_sim (ps.env replaced), TD3 through its own copy
- td3_trial reads the current error from the simulator itself (the memory's first numbers are the OLDEST step)

The original's description:

What it does
- Angles 30, 45, ..., 150 deg (9 angles). At every angle, the same 100 random axes (seed 0), so
  the angle is the only thing that changes from row to row, and both controllers get identical
  starts (all from rest): 900 slews per controller, 1,800 runs in all.
- PID: through pid_sim.run_sim (its 90 deg start is a module global, swapped for each trial;
  pid_sim.py itself is not edited), with the newest tuned gains from results/.
- TD3: the trained actor (final model) in the same simulator, recording the same quantities at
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
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import pid.pid_sim as ps
from breakage_env import BreakageEnv # --- the simulator with a damaged satellite (sits next to this script)
from history_wrapper import HistoryWrapper # --- TD3's memory (sits next to this script)
from rl.td3 import TD3, device

# --- where things are
ROOT = Path(__file__).resolve().parents[2] # --- the simulation/ folder (this file is in simulation/inertia_breakage/scripts/)
MODEL = ROOT / sys.argv[2] # --- the TD3 actor: the Phase 0 model ("before") or the one retrained on this case ("after")
LABEL = sys.argv[3] # --- "before" or "after", for the results folder's name
GAINS = ROOT / "results/2026-12-25_125344_tune_pid_gains_5slew/pid_gains.npy" # --- the Phase 0 PID gains (fixed simulator), never re-tuned
ANGLES = list(range(30, 151, 15)) # --- 30, 45, ..., 150 deg
N_AXES = 100

# --- which satellite: 0 = undamaged, 1-6 = the test cases
N = int(sys.argv[1])
if N == 0:
    I_CASE = np.diag([0.872, 0.115, 0.797])
    KEY = "undamaged"
else:
    CASE = json.load(open(ROOT / "inertia_breakage/planning/cases.json"))["cases"][N - 1]
    I_CASE = np.array(CASE["inertia_tensor"])
    KEY = CASE["key"]

state = torch.load(MODEL, map_location=device) # --- load the actor first, so a wrong path stops before a results folder is made

# --- this run's own results folder, time-stamped
OUT = ROOT / "inertia_breakage/results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_compare_phase1b_case{N}_{KEY}_{LABEL}"
OUT.mkdir(parents=True)

# --- save everything this script prints into its results folder too (not just the terminal)
class Tee:
    def __init__(self, path): self.file, self.term = open(path, "w"), sys.stdout
    def write(self, text): self.term.write(text); self.file.write(text)
    def flush(self): self.term.flush(); self.file.flush()
sys.stdout = Tee(OUT / "log.txt")

k1, k2, ki = np.load(GAINS)
print(f"PID gains from {GAINS}")

# --- Phase 1B: the reaction-wheel test (see the top of this file)
def wheel_test(I):
    dw = np.zeros(3)
    for j in range(3):
        e = BreakageEnv(I); e.reset(np.array([0.0, 0.0, 0.0, 1.0])) # --- at rest, on target
        push = np.zeros(3); push[j] = 1.0 # --- one full push on axis j only
        e.step(push); dw[j] = e.omega[j] # --- spin added about the pushed axis (what the gyro reads)
    return dw
ratio = wheel_test(I_CASE) / wheel_test(np.diag([0.872, 0.115, 0.797])) # --- how many times as easily each axis turns now
k1, k2, ki = k1 / ratio, k2 / ratio, ki / ratio # --- gains are proportional to the inertia, so divide by the ratio
print(f"wheel test: each axis (x, y, z) turns {np.round(ratio, 3)} times as easily; PID gains divided by that")
print(f"TD3 actor from {MODEL} ({LABEL})")
n_in = state["l1.weight"].shape[1] # --- the actor's number of inputs
tbenv = BreakageEnv(I_CASE) # --- TD3's own copy of the simulator, with this satellite
if n_in == 11: # --- no memory (Phase 0 and Phase 1): TD3 sees the simulator's 11 numbers directly
    K = 0
    policy = TD3(3e-4, 11, 3, 1.0)
    tenv = tbenv
else:
    K = n_in // 14 # --- the first layer has 14 x K inputs (11 observation numbers + 3 pushes per step)
    policy = TD3(3e-4, 14 * K, 3, 1.0)
    tenv = HistoryWrapper(tbenv, K) # --- what TD3 sees: its last K observations and pushes
policy.actor.load_state_dict(state)
ps.env = BreakageEnv(I_CASE) # --- the PID's simulator: the same satellite (replace env; never change ps.env.I in place)
print(f"satellite {N} ({KEY}); memory K = {K}")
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
        cur = np.array(tbenv.state) # --- the current observation, from the simulator (the memory's first numbers are the OLDEST step)
        err.append(2 * np.arccos(min(abs(cur[0]), 1.0))) # --- total pointing error (rad)
        theta.append(2 * cur[1:4] * np.sign(cur[0])) # --- error per axis (rad)
        action = policy.select_action(obs).clip(-1, 1)
        torque.append(action * tbenv.torque_scale) # --- the torque the env applies (N*m)
        obs, _, done, _ = tenv.step(action)
    spun = bool(np.linalg.norm(tbenv.omega) > tbenv.max_ang_velo)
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

np.savez(OUT / "compare_by_angle.npz", angles=ANGLES, axes=np.array(axes), N=N, inertia_tensor=I_CASE, K=K, model=str(MODEL), label=LABEL,
         ratio=ratio, k1=k1, k2=k2, ki=ki, # --- Phase 1B: the wheel test's ratios and the re-programmed PID gains
         **{f"{c}_{k}": res[c][k] for c in res for k in keys})
print(f"saved {OUT}; {len(ANGLES) * N_AXES * 2} episodes in {time.time() - t_start:.0f} s")
