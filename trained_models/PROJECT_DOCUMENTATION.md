# RL spacecraft attitude control: project guide

## 1. What the project does

A spacecraft has to rotate ("slew") from its current orientation to a target orientation and hold it there. Instead of a hand-designed controller, this project trains a neural network by reinforcement learning (RL). The network reads the orientation error and rotation rate, and outputs the torque to apply.

The code is split into three packages:

| File | Purpose |
|---|---|
| **`common/`** | Code shared by both controllers |
| `common/envs/ADCS_gym_cont.py` | Simulator with continuous torque on 3 axes |
| `common/envs/ADCS_gym_disc.py` | Simulator with 19 fixed torque choices |
| **`pid/`** | The PID controller |
| `pid/pid_sim.py` | 3D PID: control law, simulation run, gain formulas and grid-search tuning, on the continuous simulator |
| `pid/pid.ipynb` | Tunes the PID and plots baseline vs optimized gains |
| `pid/first_draft.ipynb` | Earlier 1D draft (spacecraft + reaction wheel, one axis); kept as a record, not used by the 3D code |
| `pid/pid_progress_notes.md`, `pid/pid_results.png` | Notes and results plot from the 1D PID stage |
| **`rl/`** | The reinforcement learning controllers |
| `rl/td3.py` | TD3 classes: replay buffer, actor, critics |
| `rl/train_notebook_td3.ipynb` | Trains, saves, loads and plots a TD3 agent (PyTorch) on the continuous simulator |
| `rl/stable_baselines_trainer.ipynb` | Trains a PPO agent (Stable-Baselines3) on the discrete simulator |
| `rl/trained_models/td3_10000ep/` | A trained TD3 model, its training log and charts |
| `requirements.txt`, `pyproject.toml` | Python dependencies; `pyproject.toml` makes `common`, `pid` and `rl` importable |

A trained TD3 model is included: `rl/trained_models/td3_10000ep/20200515_run3_cont.dat`, from a full 10,000-episode run. On 200 random starts (at rest, 30° to 150° away) it ended within 0.25° of the target every time, typically getting within 1° in about 10 seconds of simulated time. No PPO model is included.

## 2. Install

You need Python 3.12 (the version tested, on an Apple Silicon Mac) and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
source .venv/bin/activate
```

Without uv, use `python3.12 -m venv .venv`, activate it, then `pip install -r requirements.txt`.

The last line of `requirements.txt` (`-e .`) installs this folder's own packages (`common`, `pid`, `rl`) into the environment in editable mode. That is what lets a notebook in `pid/` or `rl/` write `from common.envs.ADCS_gym_cont import AttitudeControlEnv`, and code edits take effect without reinstalling.

A GPU is optional. The TD3 notebook uses CUDA if it is available and the CPU otherwise.

## 3. How it works

### The training loop

1. `env.reset()` picks a random rotation axis and a target 30° to 150° away. The spacecraft starts at rest.
2. The agent receives the state and chooses a torque.
3. `env.step(action)` simulates the motion and returns the new state, a reward and a `done` flag.
4. The RL algorithm uses these results to update the network, and the loop repeats.

### State (11 numbers)

| Index | Meaning |
|---|---|
| 0 | `q4`, the scalar part of the error quaternion. 1.0 means exactly on target |
| 1–3 | `q1, q2, q3`, the vector part of the error quaternion |
| 4–7 | Error quaternion rate. The code never updates it, so it is always 0 |
| 8–10 | Angular velocity about x, y, z (rad/s) |

The remaining pointing error is `2 * arccos(q4)`.

### Actions

- **Continuous:** three values from -1 to 1, multiplied by `torque_scale` (0.5).
- **Discrete:** action 0 does nothing. Actions 1–18 apply ±0.01, ±0.1 or ±1.0 on one axis, multiplied by `torque_scale`.

### Physics

The simulator integrates the rigid-body rotation equations with fourth-order Runge-Kutta at 1/240 s, compiled with Numba. The inertia is `[0.872, 0.115, 0.797]`.

Each agent step applies the torque for one integration step, then coasts for 20 more. One agent step is therefore 0.0875 s, and a 500-step episode is about 44 s of simulated time.

### Reward

| Situation | Reward |
|---|---|
| Every step | `exp(-angle / (0.14 * 2π))`, which grows as the error shrinks |
| `q4` did not increase in this step | -1 |
| Effort penalty (continuous only) | `-0.5 * norm(action)` |
| Within about 0.25° of the target | +9 per step |
| Episode ends within about 0.25° | 50 for the final step |
| Spinning too fast | -25 for the final step, and the episode ends |

The spin limit is 0.5 rad/s in the continuous simulator and 50 rad/s in the discrete one. Otherwise an episode ends after 500 steps.

### Algorithms

- **TD3** (continuous): one actor network chooses the action and two critic networks estimate its value. Using the lower of the two estimates avoids over-optimism. Past steps are stored in a replay buffer, and the networks are updated after each episode.
- **PPO** (discrete): updates the policy from recently collected steps, limiting how far each update can move it.

Both use hidden layers of 400 and 300 units.

## 4. Train a model

Open the notebooks in VS Code with the **Python (trained_models)** kernel, or start Jupyter from the repository root:

```bash
source .venv/bin/activate
jupyter notebook
```

Each notebook runs from its own folder, so file paths inside it (models, logs) are relative to `pid/` or `rl/`.

### PID

Open `pid/pid.ipynb` and run all cells. The grid search takes about 3.5 minutes, then it prints the best gains and plots baseline vs optimized.

### TD3 (the main research notebook)

1. Open `rl/train_notebook_td3.ipynb`.
2. For a quick trial, change `max_episodes` in the hyperparameter cell from 10000 to 20.
3. Run the cells from the top through the two `torch.save` cells.

Things to know:

- Stopping the training cell early is fine. The policy stays in memory, so you can still run the save cells.
- The best-scoring agent so far is saved during training as `best_actor.dat` (plus its critics).
- The final weights are only written by the save cells. Running them again overwrites the earlier files, so change `fname` to keep several models.
- A full 500-step episode takes about 1 second on an Apple M4 CPU, and the full 10,000-episode run took about 2 hours 45 minutes. A 20-episode trial finishes in under a minute, but the agent it produces is not useful.

### PPO

1. Open `rl/stable_baselines_trainer.ipynb` and run all cells. `max_episodes` works the same way here.
2. The notebook does not save the model. To keep it, run this in the empty last cell:

```python
model.save("ppo_adcs")   # writes ppo_adcs.zip
```

### Watch progress

```bash
tensorboard --logdir rl/log
```

## 5. Output

| Output | Where |
|---|---|
| Average reward and smallest pointing error over 10 test episodes, every 10 training episodes | Printed in the notebook, and logged to `log/` for TensorBoard |
| `20200515_run3_cont.dat` | Trained TD3 actor. This is the only file needed to run the agent |
| `20200515_run3_cont_critic1.dat`, `..._critic2.dat` | TD3 critics |
| `ppo_adcs.zip` | PPO model, if you save it |
| Plots of orientation, reward and angular velocity | End of the TD3 notebook |

Training is working when the average reward rises and the minimum angle falls towards 0°. The "min angle" is the closest approach in an episode, not the final error, so also check in the plots that the agent stays on target.

The outputs stored in the TD3 notebook are from the author's original 10,000-episode run:

- The average minimum angle started near 68° and got as low as 0.30°.
- It did not stay there. The last three evaluations were between 34° and 45°, so more training is not always better. If the results look good, stop and save.
- The stored reward values do not look like the current reward formula, so do not expect your numbers to match them.

## 6. Run a trained model

### TD3, in the notebook

Run the cells from the top through the one that creates `policy = TD3(...)`. Skip the training loop and the save cells. The `load_state_dict` cell already points to the included model (`trained_models/td3_10000ep/20200515_run3_cont.dat`, relative to `rl/`); to use another model, change that path. Then run from there to the end. This runs one episode and draws the plots.

### TD3, as a script

Save this as `run_td3.py` in the repository root and run `python run_td3.py`:

```python
import numpy as np
import torch
import torch.nn as nn
from common.envs.ADCS_gym_cont import AttitudeControlEnv


class Actor(nn.Module):  # same layers as in the training notebook
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(11, 400)
        self.l2 = nn.Linear(400, 300)
        self.l3 = nn.Linear(300, 3)

    def forward(self, s):
        return torch.tanh(self.l3(torch.relu(self.l2(torch.relu(self.l1(s))))))


actor = Actor()
actor.load_state_dict(torch.load("rl/trained_models/td3_10000ep/20200515_run3_cont.dat", map_location="cpu"))

env = AttitudeControlEnv(torque_scale=0.5, steps=500)
obs, done, total, angles = env.reset(), False, 0.0, []
while not done:
    with torch.no_grad():
        action = actor(torch.FloatTensor(obs).unsqueeze(0)).numpy()[0]
    obs, reward, done, _ = env.step(action)
    total += reward
    angles.append(np.degrees(2 * np.arccos(np.clip(obs[0], -1, 1))))

print(f"steps {len(angles)}, reward {total:.1f}, "
      f"closest {min(angles):.2f} deg, final {angles[-1]:.2f} deg")
```

To start from a chosen orientation error, pass a unit quaternion `[q1, q2, q3, q4]`, for example `env.reset(np.array([0., 0., 0.7071068, 0.7071068]))` for 90° about z.

### PPO

```python
from stable_baselines3 import PPO
from common.envs.ADCS_gym_disc import AttitudeControlEnv

model = PPO.load("ppo_adcs")
env = AttitudeControlEnv(torque_scale=0.5, steps=500)
obs, done, total = env.reset(), False, 0.0
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, _ = env.step(action)
    total += reward
print("reward", total)
```

## 7. Changes made to run it on current software

The simulators in `common/envs/` are unchanged.

| Change | Reason |
|---|---|
| Added `requirements.txt` and `.gitignore` | No dependency list existed; keeps the virtual environment and stray logs and models out of git, except in `rl/trained_models/` |
| Code split into `common/`, `pid/` and `rl/` packages, with `pyproject.toml` | Separates shared, PID and RL code. The TD3 classes moved unchanged from the notebook into `rl/td3.py` |
| TD3: the device message no longer requires CUDA | It crashed on machines without an NVIDIA GPU |
| TD3: `StepLR` step sizes wrapped in `int(...)` | Current PyTorch rejects floats. The values are the same |
| TD3: the load cell reads `20200515_run3_cont.dat` | It pointed to a file that is not in the repository |
| TD3: saves the best agent during training | The final agent can be worse than an earlier one |
| PPO: Stable-Baselines 2 (`PPO2`) replaced by Stable-Baselines3 (`PPO`) | The old library needs TensorFlow 1 and Python 3.7 or older. The old default hyperparameters are set explicitly, but results may still differ slightly |

## 8. Known quirks

- Warnings that Gym is unmaintained, or about "Box bound precision", are harmless.
- NumPy must stay below version 2, because Gym 0.26 does not support it.
- The TD3 notebook creates learning-rate schedulers but never steps them, so the learning rate stays constant at 3e-4.
