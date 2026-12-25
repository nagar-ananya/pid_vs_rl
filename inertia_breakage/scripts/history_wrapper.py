"""TD3's memory (Phase 2): hands the agent its last k observations and the last k pushes it made.

Adapted from the HistoryWrapper in RL Baselines3 Zoo (Raffin 2020; github.com/DLR-RM/rl-baselines3-zoo, file rl_zoo3/wrappers.py),
MIT License, Copyright (c) 2019 Antonin RAFFIN. The license text is at the bottom of this file.

Kept the same as theirs (the stacking itself):
- the input is [k observations, oldest to newest] then [k pushes, oldest to newest]: 11*k + 3*k = 14*k numbers (70 for k = 5)
- at a reset the history is emptied (zeros), and only the newest slot gets the first observation
- every step, the oldest observation and push are dropped and the new ones are added at the end

Changed only to fit this project's older simulator interface (Elkins et al.'s env):
- it wraps a gym 0.26 env instead of a gymnasium one
- reset(init_quat) passes the starting error on to the simulator and returns only the observation (the simulator returns no info)
- step returns 4 values (obs, reward, done, info), like the simulator

Why stack the pushes too: Retagne et al. (2024) stack past observations and actions for spacecraft of unknown mass (their
Section 2.5); with 5 steps the agent can connect "the force applied and the reaction of the spacecraft" (their Section 4).

Note: the CURRENT observation is the LAST 11 of the first 55 numbers, not the first 11. Code that needs the current error reads
it from the inner simulator instead (benv.state), which also keeps full precision (the history is stored as float32, like theirs).
"""
import gym
import numpy as np
from gym import spaces


class HistoryWrapper(gym.Wrapper):
    """
    Stack past observations and actions to give an history to the agent.

    :param env:
    :param horizon: Number of steps to keep in the history.
    """

    def __init__(self, env, horizon=2):
        assert isinstance(env.observation_space, spaces.Box)
        assert isinstance(env.action_space, spaces.Box)

        wrapped_obs_space = env.observation_space
        wrapped_action_space = env.action_space

        low_obs = np.tile(wrapped_obs_space.low, horizon)
        high_obs = np.tile(wrapped_obs_space.high, horizon)

        low_action = np.tile(wrapped_action_space.low, horizon)
        high_action = np.tile(wrapped_action_space.high, horizon)

        low = np.concatenate((low_obs, low_action))
        high = np.concatenate((high_obs, high_action))

        # Overwrite the observation space
        env.observation_space = spaces.Box(low=low, high=high, dtype=wrapped_obs_space.dtype)

        super().__init__(env)

        self.horizon = horizon
        self.low_action, self.high_action = low_action, high_action
        self.low_obs, self.high_obs = low_obs, high_obs
        self.low, self.high = low, high
        self.obs_history = np.zeros(low_obs.shape, low_obs.dtype)
        self.action_history = np.zeros(low_action.shape, low_action.dtype)

    def _create_obs_from_history(self):
        return np.concatenate((self.obs_history, self.action_history))

    def reset(self, init_quat=None): # --- changed: takes the starting error, returns only the observation
        # Flush the history
        self.obs_history[...] = 0
        self.action_history[...] = 0
        obs = self.env.reset(init_quat)
        self.obs_history[..., -obs.shape[-1] :] = obs
        return self._create_obs_from_history()

    def step(self, action): # --- changed: 4 return values (obs, reward, done, info), like the simulator
        obs, reward, done, info = self.env.step(action)
        last_ax_size = obs.shape[-1]

        self.obs_history = np.roll(self.obs_history, shift=-last_ax_size, axis=-1)
        self.obs_history[..., -obs.shape[-1] :] = obs

        self.action_history = np.roll(self.action_history, shift=-action.shape[-1], axis=-1)
        self.action_history[..., -action.shape[-1] :] = action
        return self._create_obs_from_history(), reward, done, info


# MIT License
#
# Copyright (c) 2019 Antonin RAFFIN
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
