"""Phase 2: train TD3 from scratch on random damaged satellites, with a memory of the last 5 steps ("prepared TD3").

A copy of rl/train_notebook_td3.ipynb (Elkins et al.'s TD3 trainer, cells 1-9), turned into a script so it can run in the
background for hours and write a log. Same reward, network layers and settings as Phase 0 (lr, batch, noise, 10,000 episodes).
Only these change (inertia_breakage/planning/PLAN.md, 8.6):
- episode n flies damaged satellite n from the bank (inertia_breakage/data/damage_bank.npz), on that satellite's own slew
- the agent sees its last 5 observations and pushes (history_wrapper.py): 70 inputs instead of 11
- the 10 validation slews are fixed (10 validation satellites from the bank, never trained on), the same at every check
- random_seed is actually used (it was set but never used in the notebook), so the run can be repeated
- everything is saved into this run's own results folder
None of the 6 test cases is ever used here.

Output (inertia_breakage/results/<time stamp>_train_td3_damage/)
- log.txt: everything printed; one line per check (every 10 episodes) = the validation curve
- final_actor.dat, final_critic1.dat, final_critic2.dat: the final model (the one used, decided 2026-12-25)
- best_actor.dat, best_critic1.dat, best_critic2.dat: the best check so far (kept for the record only)
- tensorboard/: the same curve for TensorBoard

Run from the simulation/ folder (about 3 h on the old laptop; keeps the Mac awake):
    caffeinate -i .venv/bin/python inertia_breakage/scripts/train_td3_damage.py
Smoke test (a short run, e.g. 20 episodes):
    .venv/bin/python inertia_breakage/scripts/train_td3_damage.py 20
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
from history_wrapper import HistoryWrapper # --- TD3's memory (sits next to this script)

# --- this run's own results folder, time-stamped
ROOT = Path(__file__).resolve().parents[2] # --- the simulation/ folder (this file is in simulation/inertia_breakage/scripts/)
OUT = ROOT / "inertia_breakage/results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_train_td3_damage"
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

log_interval = 10           # print avg reward after interval
random_seed = 0
gamma = 0.99                # discount for future rewards
batch_size = 100            # num of transitions sampled from replay buffer
lr = 3e-4
exploration_noise = 0.1
polyak = 0.995              # target policy update parameter (1-tau)
policy_noise = 0.2          # target policy smoothing noise
noise_clip = 0.5
policy_delay = 2            # delayed policy updates parameter
max_episodes = 10000         # max num of episodes
if len(sys.argv) > 1:
    max_episodes = int(sys.argv[1]) # --- only for a smoke test (e.g. 20 episodes); the real run uses 10,000

np.random.seed(random_seed) # --- exploration noise and replay-buffer sampling (the notebook set random_seed but never used it)
torch.manual_seed(random_seed) # --- the networks' starting weights and the target-policy noise

K = 5 # --- memory length: the last 5 observations and pushes (Retagne et al.)
BANK = np.load(ROOT / "inertia_breakage/data/damage_bank.npz") # --- the damaged satellites and their slews (make_damage_bank.py)

benv = BreakageEnv(np.diag([0.872, 0.115, 0.797]), steps=max_steps) # --- the simulator; its satellite is swapped before every episode
env = HistoryWrapper(benv, K) # --- what the agent sees: 14 x K = 70 numbers

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

#-----------------------------------------------------------
print('env hypers set.')

print(f'logdir is  {logpath} ')
print(f'memory K = {K}, state_dim = {state_dim}, seed = {random_seed}, episodes = {max_episodes}')

os.makedirs(logpath, exist_ok=True)

#-----------------------------------------------------------
# the TD3 classes (ReplayBuffer, Actor, Critic, TD3) now live in rl/td3.py
from rl.td3 import ReplayBuffer, Actor, Critic, TD3

# --- the 10 fixed validation slews: 10 validation satellites (from undamaged to the most damaged), each on its own slew
VAL = [(BANK["val_tensors"][i], BANK["val_starts"][i]) for i in BANK["val10_index"]]

#-----------------------------------------------------------
def find_agent_status(num_tests, policy):
    # run for given num episodes, calc stats, using no-noise policy
    rewsum_list = []
    meanminang_list = []
    for I_val, q_val in VAL: # --- the 10 fixed validation slews (num_tests = 10)

        done = False
        benv.I_damaged = I_val
        obs = env.reset(q_val)

        reward_list = []
        obs_list = []

        while not done:
            act = policy.select_action(obs)
            # action = action + np.random.normal(0, exploration_noise, size=env.action_space.shape[0])
            act = act.clip(env.action_space.low, env.action_space.high)
            obs, reward, done, _ = env.step(act)
            reward_list.append(reward)
            obs_list.append(np.array(benv.state)) # --- the current observation, from the simulator (the memory's first numbers are the OLDEST step)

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

    return mean_rew_sum, mean_min_ang

#-----------------------------------------------------------
policy = TD3(lr, state_dim, action_dim, max_action)

replay_buffer = ReplayBuffer()

# logging variables:
avg_reward = 0
ep_reward = 0
writer = SummaryWriter(logpath+runname)

#-----------TRAIN LOOP-----------
print(f'starting training loop...')

iternum = 0
num_tests = 10
lognum = 0
best_reward = -np.inf
t0 = time.time()

for episode in range(1, max_episodes+1):

    iternum+= 1

    benv.I_damaged = BANK["train_tensors"][episode - 1]    # --- episode n flies damaged satellite n from the bank
    state = env.reset(BANK["train_starts"][episode - 1])   # --- on its own random 30-150 deg slew, from rest

    for t in range(max_steps):
        # select action and add exploration noise:
        action = policy.select_action(state)
        action = action + np.random.normal(0, exploration_noise, size=env.action_space.shape[0])
        action = action.clip(env.action_space.low, env.action_space.high)

        # take action in env:
        next_state, reward, done, _ = env.step(action)
        replay_buffer.add((state, action, reward, next_state, float(done)))
        state = next_state

        avg_reward += reward
        ep_reward += reward

        # if episode is done then update policy:
        if done or t==(max_steps-1):
            policy.update(replay_buffer, t, batch_size, gamma, polyak, policy_noise, noise_clip, policy_delay)
            break

    # logging updates:
    ep_reward = 0

    # print avg reward every log interval:
    if episode % log_interval == 0:
        lognum += 1
        # not necessary for us here: I dont use it
        avg_reward = int(avg_reward / log_interval)

        mean_rew_sum, mean_min_ang = find_agent_status(num_tests, policy)

        writer.add_scalar(f"mean cumul. reward over {num_tests} episodes", mean_rew_sum, lognum)
        writer.add_scalar(f"mean min ang over {num_tests} episodes", mean_min_ang, lognum)

        print(f'episode {episode} ({time.time() - t0:.0f} s): mean cum. reward = {mean_rew_sum}, mean min ang = {mean_min_ang}', flush=True)

        # keep a copy of the best agent so far (the final one may be worse)
        if mean_rew_sum > best_reward:
            best_reward = mean_rew_sum
            torch.save(policy.actor.state_dict(), OUT / 'best_actor.dat')
            torch.save(policy.critic_1.state_dict(), OUT / 'best_critic1.dat')
            torch.save(policy.critic_2.state_dict(), OUT / 'best_critic2.dat')
            print(f'  saved new best at episode {episode}')

#-----------------------------------------------------------
# --- the final model (the one used, decided 2026-12-25)
torch.save(policy.actor.state_dict(), OUT / 'final_actor.dat')
torch.save(policy.critic_1.state_dict(), OUT / 'final_critic1.dat')
torch.save(policy.critic_2.state_dict(), OUT / 'final_critic2.dat')
print(f'saved {OUT}; {max_episodes} episodes in {time.time() - t0:.0f} s')
