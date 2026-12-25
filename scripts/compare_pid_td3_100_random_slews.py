"""Compare the PID and the trained TD3 agent on the SAME 100 random slews (no inertia breakage).

What it does
- Builds 101 starting orientations: the PID's own 90 deg tuning slew, then 100 random slews
  (random axis, 30-150 deg, seed 0), the same range TD3 was trained on.
- Runs both controllers on every one, from rest, in the same simulator.
    PID: through pid_sim.run_sim (its 90 deg start is a module global, swapped for each trial;
         pid_sim.py itself is not edited), with the newest tuned gains from results/.
    TD3: the trained actor (final model), recording the same quantities at the same moments as
         run_sim (the observation before each action).
- Scores both with ONE metric function: final error, settling time to the 2%, 1 deg, 0.5 deg and
  0.25 deg bands, overshoot along the starting axis, RMS torque, spin-outs, success.
  It checks that this function agrees with run_sim's own settling time and overshoot.

Input:  the newest results/*_tune_pid_gains_5slew/pid_gains.npy (run tune_pid_gains_5slew.py first)
Output: results/<time stamp>_compare_pid_td3_100_random_slews/log.txt (the summary it prints)

Run from the simulation/ folder:  .venv/bin/python scripts/compare_pid_td3_100_random_slews.py   (~1-2 min)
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
MODEL = ROOT / "rl/trained_models/td3_10000ep/20200515_run3_cont.dat" # --- the trained TD3 actor (final model)
GAINS = sorted(ROOT.glob("results/*_tune_pid_gains_5slew/pid_gains.npy"))[-1] # --- newest tuned PID gains (folders sort by time stamp)
N_RANDOM = 100

# --- this run's own results folder, time-stamped
OUT = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_compare_pid_td3_100_random_slews"
OUT.mkdir(parents=True)

# --- save everything this script prints into its results folder too (not just the terminal)
class Tee:
    def __init__(self, path): self.file, self.term = open(path, "w"), sys.stdout
    def write(self, text): self.term.write(text); self.file.write(text)
    def flush(self): self.term.flush(); self.file.flush()
sys.stdout = Tee(OUT / "log.txt")

t_start = time.time()
k1, k2, ki = np.load(GAINS)
print(f"PID gains from {GAINS.parent.name}: k1={np.round(k1, 4)} k2={np.round(k2, 4)} ki={np.round(ki, 4)}")
for ax, inertia in enumerate(ps.i_sc):
    poles = np.roots([inertia, k2[ax], k1[ax], ki[ax]])   # I s^3 + k2 s^2 + k1 s + ki = 0
    print(f"  axis {'xyz'[ax]} closed-loop poles (1/s): {np.round(np.sort(poles.real), 4)}")

# --- the trained TD3 agent, in its own copy of the simulator
policy = TD3(3e-4, 11, 3, 1.0)
print(" ", policy.actor.load_state_dict(torch.load(MODEL, map_location=device)))
tenv = AttitudeControlEnv(torque_scale=0.5, steps=500)
t_grid = ps.t # --- time of each control step (0.0875 s apart, 500 steps)


def pid_trial(q0, axis, angle):
    # --- one PID run from starting quaternion q0 (swaps run_sim's 90 deg start for this one)
    ps.theta0, ps.theta0_axis, ps.theta0_angle = q0, axis, angle
    err, theta, _, torque, _, ts, os_, _ = ps.run_sim(k1, k2, ki)
    spun = bool(np.linalg.norm(ps.env.omega) > ps.env.max_ang_velo)
    return err, theta, torque, spun, ts, os_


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


def settle_time(err, band, spun):
    """Time after which the error stays inside the band to the end (run_sim's rule)."""
    outside = np.flatnonzero(err > band)
    if spun or (len(outside) and outside[-1] == len(err) - 1):
        return np.inf
    return t_grid[outside[-1] + 1] if len(outside) else 0.0


def metrics(err, theta, torque, spun, axis, angle):
    # --- the shared metric code: the same function scores both controllers
    return dict(
        final=np.rad2deg(err[-1]),
        ts2=settle_time(err, 0.02 * angle, spun),
        ts025=settle_time(err, np.deg2rad(0.25), spun),
        ts1=settle_time(err, np.deg2rad(1.0), spun),
        ts05=settle_time(err, np.deg2rad(0.5), spun),
        os=max(0.0, -np.rad2deg((theta @ axis).min())),
        rms=np.sqrt(np.mean(torque ** 2)),
        spun=spun,
        ok=(not spun) and np.rad2deg(err[-1]) <= 0.25,
        angle=np.rad2deg(angle),
    )


# trial list: the PID's own tuning slew first, then random slews from TD3's training range
trials = [(ps.theta0.copy(), ps.theta0_axis.copy(), ps.theta0_angle)]
rng = np.random.default_rng(0)
for _ in range(N_RANDOM):
    phi, cos_t = rng.uniform(0, 2 * np.pi), rng.uniform(-1, 1) # --- random axis, uniform over the sphere
    sin_t = np.sqrt(1 - cos_t ** 2)
    axis = np.array([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t])
    angle = np.deg2rad(rng.uniform(30, 150))
    trials.append((np.append(axis * np.sin(angle / 2), np.cos(angle / 2)), axis, angle))

# --- run both controllers on every trial
res = {"PID": [], "TD3": []}
t_start = time.time()
for q0, axis, angle in trials:
    err, theta, torque, spun, ts, os_ = pid_trial(q0, axis, angle)
    m = metrics(err, theta, torque, spun, axis, angle)
    assert (m["ts025"] == ts) and np.isclose(m["os"], os_), "shared metric code disagrees with run_sim"
    res["PID"].append(m)
    res["TD3"].append(metrics(*td3_trial(q0), axis, angle))
print(f"ran {len(trials)} trials x 2 controllers in {time.time() - t_start:.0f} s")


def fmt_t(x):
    return "never" if np.isinf(x) else f"{x:.1f} s"


# --- summary: the tuning slew, then the 100 random slews
print("\n== the PID's tuning slew (90 deg about [1,1,1]/sqrt3) ==")
for name in res:
    m = res[name][0]
    print(f"{name}: final {m['final']:.3f} deg | settle 2% band {fmt_t(m['ts2'])} | settle 1 deg {fmt_t(m['ts1'])} | "
          f"settle 0.25 deg {fmt_t(m['ts025'])} | overshoot {m['os']:.3f} deg | RMS torque {m['rms']:.4f} N*m | spun out {m['spun']}")

print(f"\n== {N_RANDOM} random slews, 30-150 deg, random axis (seed 0), identical for both ==")
for name in res:
    ms = res[name][1:]
    final = np.array([m["final"] for m in ms])
    ang = np.array([m["angle"] for m in ms])

    def med_settled(key):
        v = np.array([m[key] for m in ms])
        fin = v[np.isfinite(v)]
        return f"{len(fin)}/{len(v)} settle, median {np.median(fin):.1f} s" if len(fin) else f"0/{len(v)} settle"

    print(f"{name}: final error median {np.median(final):.3f} deg, 90th pct {np.percentile(final, 90):.3f}, max {final.max():.3f} | "
          f"end within 0.25 deg: {sum(m['ok'] for m in ms)}/{len(ms)} | spin-outs: {sum(m['spun'] for m in ms)}")
    print(f"     2% band: {med_settled('ts2')} | 1 deg band: {med_settled('ts1')} | 0.5 deg band: {med_settled('ts05')} | 0.25 deg band: {med_settled('ts025')} | "
          f"overshoot median {np.median([m['os'] for m in ms]):.3f} deg | RMS torque median {np.median([m['rms'] for m in ms]):.4f} N*m")
    small, large = final[ang < 90], final[ang >= 90]
    print(f"     final error by slew size: <90 deg median {np.median(small):.3f} ({len(small)} slews), "
          f">=90 deg median {np.median(large):.3f} ({len(large)} slews)")
print(f"saved {OUT}")
