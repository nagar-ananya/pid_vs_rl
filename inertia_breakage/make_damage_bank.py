"""Make the bank of random damaged satellites for Phase 2.

What it does
- Draws random wing damage on the LM 50 model: the same kinds as the 6 test cases, but never the 6 cases themselves.
    undamaged 20%, corner clipped 25%, hole punched 20%, wing broken 35%; random sizes, positions and wings
- Works out each satellite's inertia tensor with apply_case (lm50_model.py), the same code that made the 6 test cases.
- Gives each satellite its own random slew, so the training run has nothing random left to pick.
- Picks the 10 validation slews that TD3's training is checked on, and the robust PID's 5 tuning satellites.

Output (inertia_breakage/data/)
- damage_bank.npz: the inertia tensors, damage types and slews
- damage_bank_params.json: each satellite's random choices, readable

Run from the simulation/ folder:  .venv/bin/python inertia_breakage/make_damage_bank.py   (a few seconds)
"""
import json
from pathlib import Path

import numpy as np

from lm50_model import apply_case, tip_corner, L, W, Y0, I_SIM

HERE = Path(__file__).resolve().parent
(HERE / "data").mkdir(exist_ok=True)


def random_damage(rng):
    # --- one random damaged satellite: its type, its random choices, and the damage in the form apply_case wants
    kind = str(rng.choice(["undamaged", "corner", "hole", "break"], p=[0.20, 0.25, 0.20, 0.35]))
    side = int(rng.choice([+1, -1])) # --- +1 = the +y wing, -1 = the -y wing

    if kind == "undamaged":
        params = {}
        lost = lambda s, z: np.zeros_like(s, dtype=bool) # --- nothing lost

    if kind == "corner":
        frac_len = rng.uniform(0.05, 0.5) # --- how far along the edge, fraction of the wing's length
        frac_h = rng.uniform(0.2, 1.0)    # --- how far down the tip, fraction of the wing's height
        top = int(rng.choice([+1, -1]))   # --- +1 = top corner, -1 = bottom corner
        if rng.uniform() < 0.3:
            side = 0                      # --- 0 = the same corner off both wings (like case 5)
        params = dict(frac_len=frac_len, frac_h=frac_h, top=top)
        lost = lambda s, z: tip_corner(s, top * z, frac_len, frac_h)

    if kind == "hole":
        start = rng.uniform(0.05, 0.9)    # --- where it starts, fraction of the way out
        length = rng.uniform(0.05, 0.3)   # --- how long, fraction of the wing's length
        height = rng.uniform(0.1, 0.9)    # --- how tall, fraction of the wing's height
        middle = rng.uniform(-(1 - height) / 2, (1 - height) / 2) # --- its middle, up or down from the wing's middle (keeps it inside the wing)
        params = dict(start=start, length=length, height=height, middle=middle)
        lost = lambda s, z: (s >= start * L) & (s < (start + length) * L) & (np.abs(z - middle * W) < height * W / 2)

    if kind == "break":
        u = rng.uniform(0, 1)             # --- share of the wing's inertia lost (0 = none, 1 = the whole wing)
        keep = (np.cbrt((Y0 + L) ** 3 - u * ((Y0 + L) ** 3 - Y0 ** 3)) - Y0) / L # --- where it breaks, fraction of the wing kept
        params = dict(keep=keep)
        lost = lambda s, z: s >= keep * L

    return kind, dict(side=side, **params), dict(side=side, lost=lost)


def random_start(rng):
    # --- a random slew from rest, like the original training: axis uniform over the sphere, angle 30-150 deg
    phi, cos_t = rng.uniform(0, 2 * np.pi), rng.uniform(-1, 1)
    sin_t = np.sqrt(1 - cos_t ** 2)
    axis = np.array([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t])
    angle = np.deg2rad(rng.uniform(30, 150))
    return np.append(axis * np.sin(angle / 2), np.cos(angle / 2)) # --- axis-angle -> quaternion [q1, q2, q3, q4]


def make_set(n, seed):
    # --- n random satellites, each with its own slew, all from one seed (same seed = same bank)
    rng = np.random.default_rng(seed)
    tensors, kinds, params, starts, array_kept = [], [], [], [], []
    for _ in range(n):
        kind, p, damage = random_damage(rng)
        result, _ = apply_case(damage) # --- cut the piece off; gives the new inertia tensor, array kept, ...
        tensors.append(result["inertia_tensor"])
        kinds.append(kind)
        params.append(p)
        array_kept.append(result["array_kept_pct"])
        starts.append(random_start(rng))
    return np.array(tensors), np.array(kinds), params, np.array(starts), np.array(array_kept)


train_I, train_kind, train_params, train_starts, train_array = make_set(10000, seed=1) # --- one per training episode, in order
val_I, val_kind, val_params, val_starts, val_array = make_set(200, seed=2)            # --- for watching training; never trained on

# --- checks: every tensor is a real inertia (symmetric, positive, each principal moment at most the other two together),
#     and every satellite keeps at least 50% of its solar array (the "still operable" rule)
for I in np.concatenate([train_I, val_I]):
    m = np.linalg.eigvalsh(I) # --- principal moments, smallest first
    assert np.allclose(I, I.T) and m[0] > 0 and m[2] <= m[0] + m[1] + 1e-12
assert min(train_array.min(), val_array.min()) >= 50

# --- the 10 validation slews that training is checked on: spread from undamaged to the most damaged
val_ixx = val_I[:, 0, 0] / I_SIM[0] # --- fraction of Ixx kept
val10_index = [int(np.argmin(np.abs(val_ixx - f))) for f in [1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55]]
assert len(set(val10_index)) == 10

# --- the robust PID's 5 tuning satellites: undamaged, then 4 from mild to severe
train_ixx = train_I[:, 0, 0] / I_SIM[0]
pid_index = [int(np.argmin(np.abs(train_ixx - f))) for f in [1.00, 0.88, 0.76, 0.64, 0.53]]

# --- summary, and how close the bank comes to each test case (fraction kept on x, y, z; distance in percentage points)
for kind in ["undamaged", "corner", "hole", "break"]:
    k = train_kind == kind
    print(f"{kind:9s}: {k.sum():5d} training satellites, Ixx kept {100 * train_ixx[k].min():.1f}-{100 * train_ixx[k].max():.1f}%")
train_frac = np.diagonal(train_I, axis1=1, axis2=2) / I_SIM
for case in json.load(open(HERE / "planning" / "cases.json"))["cases"]:
    dist = 100 * np.linalg.norm(train_frac - np.array(case["fraction_remaining"]), axis=1)
    print(f"case {case['id']} ({case['key']}): nearest training satellite {dist.min():.2f} points away ({train_kind[dist.argmin()]}), {(dist < 2).sum()} within 2 points")
print("validation slews, Ixx kept (%):", np.round(100 * val_ixx[val10_index], 1))
print("PID tuning satellites, Ixx kept (%):", np.round(100 * train_ixx[pid_index], 1))

np.savez(HERE / "data/damage_bank.npz",
         train_tensors=train_I, train_types=train_kind, train_starts=train_starts,
         val_tensors=val_I, val_types=val_kind, val_starts=val_starts,
         val10_index=val10_index, pid_tensors=train_I[pid_index])
(HERE / "data/damage_bank_params.json").write_text(json.dumps(dict(train=train_params, val=val_params), indent=1))
print(f"saved {HERE / 'data'}")
