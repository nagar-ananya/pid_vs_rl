"""Save every decision of one TD3 slew to a json file, for an animation of the slew (no inertia breakage).

What it does
- Runs the trained TD3 agent (final model) once, from rest, on one slew:
  30 deg about the diagonal axis [1,1,1]/sqrt3 by default (the same run as trace_td3_one_slew.py).
- Saves the "first 4 decisions" table of docs/td3_logic_walkthrough.md, extended to every decision (500):
  for each decision, what the agent sees, what it decides (the (x, y, z) push) and the result.

Output (results/<time stamp>_export_td3_slew_to_json/)
- td3_<angle>deg_slew.json:
  - slew, model, dt_s (0.0875 s between decisions), n_decisions, spun_out, and what each field means
  - decisions: one entry per decision, in order:
    - decision: 1 to 500
    - t_s: time of the decision (s)
    - error_deg: pointing error the agent sees (deg)
    - quaternion: the error quaternion the agent sees, [q1, q2, q3, q4] (q4 = cos(error/2));
      the target never moves, so this is the satellite's orientation relative to the target
    - spin_deg_per_s: [x, y, z] spin the agent sees (deg/s)
    - push: [x, y, z], what the network decides, each -1 to 1 (x 0.5 Nm = the torque about that axis)
    - error_after_deg: pointing error 0.0875 s later, after the push and the coast (deg)
  - end_state: error_deg, quaternion and spin_deg_per_s after the last decision (the last frame)
- log.txt: the summary it prints

Run from the simulation/ folder:  .venv/bin/python scripts/export_td3_slew_to_json.py [angle in deg]   (a few seconds)
"""
import json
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
OUT = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_export_td3_slew_to_json"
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

error_deg = lambda obs: np.rad2deg(2 * np.arccos(min(abs(obs[0]), 1.0))) # --- pointing error (deg)
quat = lambda obs: [float(obs[1]), float(obs[2]), float(obs[3]), float(obs[0])] # --- obs holds (q4, q1, q2, q3); saved as [q1, q2, q3, q4]
spin = lambda obs: [float(w) for w in np.rad2deg(obs[8:11])] # --- spin per axis x y z (deg/s)

# --- one run, the same as trace_td3_one_slew.py, keeping every decision
a = np.deg2rad(ANGLE)
obs = env.reset(np.append(AXIS * np.sin(a / 2), np.cos(a / 2))) # --- start 30 deg off, at rest
decisions, done, n = [], False, 0
while not done:
    row = dict(decision=n + 1, t_s=n * dt, error_deg=float(error_deg(obs)), quaternion=quat(obs), spin_deg_per_s=spin(obs)) # --- what the agent sees
    action = policy.select_action(obs).clip(-1, 1) # --- the network's decision: 3 numbers, -1 to 1
    row["push"] = [float(p) for p in action] # --- the (x, y, z) push
    obs, _, done, _ = env.step(action) # --- push for 1/240 s, then coast for 20/240 s
    row["error_after_deg"] = float(error_deg(obs)) # --- the result, 0.0875 s later
    decisions.append(row)
    n += 1
spun = bool(np.linalg.norm(env.omega) > env.max_ang_velo)

out = dict(
    slew=dict(angle_deg=ANGLE, axis=[float(x) for x in AXIS], start="at rest", controller="TD3 (final model)"),
    model=str(MODEL.relative_to(ROOT)),
    dt_s=dt, n_decisions=len(decisions), spun_out=spun,
    fields=dict(
        decision="1 to n_decisions",
        t_s="time of the decision (s)",
        error_deg="pointing error the agent sees (deg)",
        quaternion="error quaternion the agent sees, [q1, q2, q3, q4], q4 = cos(error/2); the target never moves, so this is the satellite's orientation relative to the target",
        spin_deg_per_s="[x, y, z] spin the agent sees (deg/s)",
        push="[x, y, z] push the network decides, each -1 to 1 (x 0.5 Nm torque about that axis, for 1/240 s, then 20/240 s of coasting)",
        error_after_deg="pointing error after the push and the coast, 0.0875 s later (deg)",
    ),
    end_state=dict(error_deg=float(error_deg(obs)), quaternion=quat(obs), spin_deg_per_s=spin(obs)), # --- after the last decision
)
# --- write it with one decision per line, so the file is easy to read
path = OUT / f"td3_{ANGLE:.0f}deg_slew.json"
text = json.dumps(out, indent=2)[:-2] + ',\n  "decisions": [\n' + ",\n".join("    " + json.dumps(d) for d in decisions) + "\n  ]\n}\n"
path.write_text(text)
json.loads(path.read_text()) # --- make sure the file is valid json

print(f"TD3, {ANGLE:.0f} deg about [1,1,1]/sqrt3, from rest; {len(decisions)} decisions; spun out: {spun}")
for d in decisions[:4]:
    print(f"  decision {d['decision']}: t {d['t_s']:.2f} s | sees {d['error_deg']:.2f} deg | push ({d['push'][0]:+.2f}, {d['push'][1]:+.2f}, {d['push'][2]:+.2f}) | after {d['error_after_deg']:.2f} deg")
print(f"  ...\n  decision {decisions[-1]['decision']}: t {decisions[-1]['t_s']:.2f} s | push {np.round(decisions[-1]['push'], 8).tolist()} | after {decisions[-1]['error_after_deg']:.4f} deg")
print(f"saved {path}")
