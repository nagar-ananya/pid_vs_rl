"""Phase 1B (TD3 retrains, the PID re-programs its gains from a reaction-wheel test): the TD3 side. After the damage, keep training
the Phase 0 TD3 agent on ONE damaged satellite until it's back on target.

A labeled copy of train_td3_phase1.py (the Phase 1A trainer), 2026-12-29. Only the labels change (this docstring and the results
folder's name): TD3 retrains exactly as in Phase 1A (same code, seed, start model and bar), so the only difference between 1A and
1B is the PID (compare_phase1b_by_angle.py). Fly the model it uses (model_used in summary.json) with compare_phase1b_by_angle.py.

train_td3_phase1.py's description:

A copy of train_td3_damage.py (the Phase 2 trainer: Elkins et al.'s TD3 notebook as a script). Same reward, network layers
and settings (lr, batch, noise). Only these change:
- the satellite is one of the 6 test cases, chosen on the command line, and stays the same for every episode
  (no bank satellites, no memory: TD3 sees the same 11 numbers as in Phase 0)
- training starts from the Phase 0 model (P0 below: its best actor and both critics), not from random weights
- the same training as the Phase 0 run: the spin warning (training only), a 5e5 replay buffer, the bank's seeded slews
- warm-up: the first 50 episodes (25,000 steps) are flown by the unchanged Phase 0 model (with the usual exploration noise)
  and only fill the replay buffer; learning starts at episode 51. Without it, the buffer starts empty and the first
  ~500 updates all come from one slew, which knocked a trained agent off target in the code check (method log, Phase 1).
  The warm-up episodes count toward the episodes to recover (in orbit they would be flown too).
- before any training (episode 0), then every 50 episodes, the agent flies the same 50 validation slews (val_starts[:50])
  on this damaged satellite; it stops at the first check that passes the bar (decided 2026-12-29):
  at least 45 of 50 end within 0.25 deg, and at most 1 spin-out
- the model that passed is confirmed on the next 50 validation slews (val_starts[50:100]), never used to pick it
- at most max_episodes episodes; if no check passes by then, the case is "not recovered" and the best check is used

Output (inertia_breakage/results/<time stamp>_train_td3_phase1b_case<N>_<key>/)
- log.txt: everything printed; one line per check = the recovery curve
- recovered_actor.dat, recovered_critic1.dat, recovered_critic2.dat: the model that passed (the one used)
- best_actor.dat, best_critic1.dat, best_critic2.dat: the best check by mean reward (used only if nothing passed)
- final_actor.dat, final_critic1.dat, final_critic2.dat: where training stopped
- summary.json: recovered or not, episodes and simulated slew time to recover, computer time, the confirmation
- tensorboard/: the same curve for TensorBoard

Run from the simulation/ folder, once per case (keeps the Mac awake):
    caffeinate -i .venv/bin/python inertia_breakage/scripts/train_td3_phase1b.py 6
Smoke test (a short run, e.g. 100 episodes):
    .venv/bin/python inertia_breakage/scripts/train_td3_phase1b.py 6 100
"""
import os
import math
import numpy as np
import json
import multiprocessing
import sys
import time
from datetime import datetime
from pathlib import Path

import gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from tensorboardX import SummaryWriter

from breakage_env import BreakageEnv # --- the simulator with a damaged satellite (sits next to this script)

# --- which damaged satellite: 1-6 = the test cases in inertia_breakage/planning/cases.json
ROOT = Path(__file__).resolve().parents[2] # --- the simulation/ folder (this file is in simulation/inertia_breakage/scripts/)
N = int(sys.argv[1])
CASE = json.load(open(ROOT / "inertia_breakage/planning/cases.json"))["cases"][N - 1]
I_CASE = np.array(CASE["inertia_tensor"])
KEY = CASE["key"]
P0 = ROOT / "rl/trained_models/td3_10000ep_spinfix_buf5e5" # --- the Phase 0 model that passed its bar: best_actor.dat, best_critic1.dat, best_critic2.dat

# --- this run's own results folder, time-stamped
OUT = ROOT / "inertia_breakage/results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_train_td3_phase1b_case{N}_{KEY}"
OUT.mkdir(parents=True)

# --- save everything this script prints into its results folder too (not just the terminal)
class Tee:
    def __init__(self, path): self.file, self.term = open(path, "w"), sys.stdout
    def write(self, text): self.term.write(text); self.file.write(text)
    def flush(self): self.term.flush(); self.file.flush()
sys.stdout = Tee(OUT / "log.txt")

#-----------------------------------------------------------
if torch.cuda.is_available():
    device = 'cuda:0'
else:
    device = 'cpu'

# find GPU, number of cores available
num_cores = multiprocessing.cpu_count()

print(f'rolling on {torch.cuda.get_device_name(torch.cuda.current_device()) if torch.cuda.is_available() else device}')
print(f'we have {num_cores} cores available')

#-----------------------------------------------------------
logpath = str(OUT) + "/"
runname = "tensorboard"

max_steps = 500

log_interval = 50           # print avg reward after interval # --- was 10; the same 50 slews every 50 episodes as the Phase 0 run
random_seed = 0
gamma = 0.99                # discount for future rewards
batch_size = 100            # num of transitions sampled from replay buffer
lr = 3e-4
exploration_noise = 0.1
polyak = 0.995              # target policy update parameter (1-tau)
policy_noise = 0.2          # target policy smoothing noise
noise_clip = 0.5
policy_delay = 2            # delayed policy updates parameter
max_episodes = 2000         # max num of episodes # --- the cap: if it isn't back on target by then, the case is "not recovered"
if len(sys.argv) > 2:
    max_episodes = int(sys.argv[2]) # --- only for a smoke test (e.g. 100 episodes)
warmup_episodes = 50 # --- the first 50 episodes only fill the replay buffer (25,000 steps); learning starts after them

np.random.seed(random_seed) # --- exploration noise and replay-buffer sampling (the notebook set random_seed but never used it)
torch.manual_seed(random_seed) # --- the target-policy noise (the starting weights come from the Phase 0 model)

BANK = np.load(ROOT / "inertia_breakage/data/damage_bank.npz") # --- the seeded slews (the same ones as the Phase 0 run)
VAL = BANK["val_starts"][:50] # --- the 50 validation slews, checked every 50 episodes (the same as Phase 0's)
CONFIRM = BANK["val_starts"][50:100] # --- the next 50, only for confirming the model that passed

benv = BreakageEnv(I_CASE, steps=max_steps) # --- the damaged satellite, the same in every episode
env = benv # --- no memory: TD3 sees the same 11 numbers as in Phase 0

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

#-----------------------------------------------------------
print('env hypers set.')

print(f'logdir is  {logpath} ')
print(f'case {N} ({KEY}), starting from {P0}, seed = {random_seed}, at most {max_episodes} episodes, warm-up {warmup_episodes} episodes')

os.makedirs(logpath, exist_ok=True)

#-----------------------------------------------------------
# the TD3 classes (ReplayBuffer, Actor, Critic, TD3) now live in rl/td3.py
from rl.td3 import ReplayBuffer, Actor, Critic, TD3

#-----------------------------------------------------------
def find_agent_status(starts, policy):
    # run for given num episodes, calc stats, using no-noise policy
    rewsum_list = []
    meanminang_list = []
    spins = 0 # --- how many of the slews spun out
    ended_in = 0 # --- how many ended within 0.25 deg (without spinning out)
    for q_val in starts: # --- the same fixed slews at every check

        done = False
        obs = env.reset(q_val.copy())

        reward_list = []
        obs_list = []

        while not done:
            act = policy.select_action(obs)
            # action = action + np.random.normal(0, exploration_noise, size=env.action_space.shape[0])
            act = act.clip(env.action_space.low, env.action_space.high)
            obs, reward, done, _ = env.step(act)
            reward_list.append(reward)
            obs_list.append(obs)
        spin = bool(np.linalg.norm(benv.omega) > benv.max_ang_velo) # --- did this slew spin out?
        err = 2*np.arccos(min(1.0, abs(obs[0])))*(180/np.pi) # --- final error, deg
        spins += spin
        ended_in += (not spin) and (err <= 0.25)

        q4 = [i[0] for i in obs_list]
        q1 = [i[1] for i in obs_list]
        q2 = [i[2] for i in obs_list]
        q3 = [i[3] for i in obs_list]

        curr_minang = 2*np.arccos(np.max(q4))*(180/np.pi)
        curr_rew_sum = np.sum(reward_list)

        rewsum_list.append(curr_rew_sum)
        meanminang_list.append(curr_minang)

    mean_min_ang = np.mean(meanminang_list)
    mean_rew_sum = np.mean(rewsum_list)

    return mean_rew_sum, mean_min_ang, spins, ended_in

def passes(spins, ended_in):
    return ended_in >= 45 and spins <= 1 # --- the pass bar (decided 2026-12-29)

def save(policy, name):
    torch.save(policy.actor.state_dict(), OUT / f'{name}_actor.dat')
    torch.save(policy.critic_1.state_dict(), OUT / f'{name}_critic1.dat')
    torch.save(policy.critic_2.state_dict(), OUT / f'{name}_critic2.dat')

#-----------------------------------------------------------
policy = TD3(lr, state_dim, action_dim, max_action)

# --- start from the Phase 0 model, not from random weights; the target networks start as copies of it
policy.actor.load_state_dict(torch.load(P0 / 'best_actor.dat', map_location=device))
policy.critic_1.load_state_dict(torch.load(P0 / 'best_critic1.dat', map_location=device))
policy.critic_2.load_state_dict(torch.load(P0 / 'best_critic2.dat', map_location=device))
policy.actor_target.load_state_dict(policy.actor.state_dict())
policy.critic_1_target.load_state_dict(policy.critic_1.state_dict())
policy.critic_2_target.load_state_dict(policy.critic_2.state_dict())

replay_buffer = ReplayBuffer(max_size=5e5) # --- the same buffer as the Phase 0 run

# logging variables:
avg_reward = 0
ep_reward = 0
writer = SummaryWriter(logpath+runname)

#-----------TRAIN LOOP-----------
print(f'starting training loop...')

iternum = 0
num_tests = 50 # --- the same 50 slews at every check
lognum = 0
t0 = time.time()
train_steps = 0 # --- simulated control steps flown while training (0.0875 s each)

# --- episode 0: the unchanged Phase 0 model on the damaged satellite, before any training
mean_rew_sum, mean_min_ang, spins, ended_in = find_agent_status(VAL, policy)
print(f'episode 0 (0 s): mean cum. reward = {mean_rew_sum}, mean min ang = {mean_min_ang}, within 0.25 deg = {ended_in}/{num_tests}, spin-outs = {spins}/{num_tests}', flush=True)
best_reward = mean_rew_sum
save(policy, 'best')
recovered_at = None # --- the episode of the first check that passes the bar
if passes(spins, ended_in):
    recovered_at = 0
    save(policy, 'recovered')
    print('  already passes the bar: nothing to retrain')

for episode in range(1, max_episodes+1):
    if recovered_at is not None:
        break # --- back on target: stop training

    iternum+= 1

    state = env.reset(BANK["train_starts"][episode - 1].copy()) # --- the bank's seeded 30-150 deg slews, on the damaged satellite

    for t in range(max_steps):
        # select action and add exploration noise:
        action = policy.select_action(state)
        action = action + np.random.normal(0, exploration_noise, size=env.action_space.shape[0])
        action = action.clip(env.action_space.low, env.action_space.high)

        # take action in env:
        next_state, reward, done, _ = env.step(action)
        reward -= 10 * max(0, (np.linalg.norm(benv.omega) - 0.4) / 0.1) # --- the Phase 0 spin warning: 0 below 0.4 rad/s, -10 per step at 0.5 (training only)
        replay_buffer.add((state, action, reward, next_state, float(done)))
        state = next_state
        train_steps += 1

        avg_reward += reward
        ep_reward += reward

        # if episode is done then update policy:
        if done or t==(max_steps-1):
            if episode > warmup_episodes: # --- warm-up: no learning in the first 50 episodes, they only fill the buffer
                policy.update(replay_buffer, t, batch_size, gamma, polyak, policy_noise, noise_clip, policy_delay)
            break

    # logging updates:
    ep_reward = 0

    # print avg reward every log interval:
    if episode % log_interval == 0:
        lognum += 1
        # not necessary for us here: I dont use it
        avg_reward = int(avg_reward / log_interval)

        mean_rew_sum, mean_min_ang, spins, ended_in = find_agent_status(VAL, policy)

        writer.add_scalar(f"mean cumul. reward over {num_tests} episodes", mean_rew_sum, lognum)
        writer.add_scalar(f"mean min ang over {num_tests} episodes", mean_min_ang, lognum)

        print(f'episode {episode} ({time.time() - t0:.0f} s): mean cum. reward = {mean_rew_sum}, mean min ang = {mean_min_ang}, within 0.25 deg = {ended_in}/{num_tests}, spin-outs = {spins}/{num_tests}', flush=True)

        # keep a copy of the best agent so far (the final one may be worse)
        if mean_rew_sum > best_reward:
            best_reward = mean_rew_sum
            save(policy, 'best')
            print(f'  saved new best at episode {episode}')

        if passes(spins, ended_in): # --- back on target
            recovered_at = episode
            save(policy, 'recovered')
            print(f'  passes the bar at episode {episode}: back on target')

#-----------------------------------------------------------
train_s = time.time() - t0
save(policy, 'final')

# --- confirm the model that is used on the next 50 validation slews (never used to pick it)
used = 'recovered' if recovered_at is not None else 'best'
check = TD3(lr, state_dim, action_dim, max_action)
check.actor.load_state_dict(torch.load(OUT / f'{used}_actor.dat', map_location=device))
c_rew, c_ang, c_spins, c_ended = find_agent_status(CONFIRM, check)
c_pass = passes(c_spins, c_ended)
print(f'{used} model on val_starts[50:100]: within 0.25 deg = {c_ended}/50, spin-outs = {c_spins}/50 -> {"PASS" if c_pass else "FAIL"}')

summary = dict(case=N, key=KEY, start_model=str(P0), max_episodes=max_episodes, warmup_episodes=warmup_episodes,
               recovered=recovered_at is not None, episodes_to_recover=recovered_at,
               simulated_training_hours=train_steps * 0.0875 / 3600, computer_minutes=train_s / 60,
               model_used=f'{used}_actor.dat', confirm_within_025=int(c_ended), confirm_spin_outs=int(c_spins), confirm_pass=bool(c_pass))
json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1)
print(f'case {N} ({KEY}): ' + ('back on target after ' + str(recovered_at) + ' episodes' if recovered_at is not None else f'not recovered within {max_episodes} episodes'))
print(f'saved {OUT}; {train_s:.0f} s')
