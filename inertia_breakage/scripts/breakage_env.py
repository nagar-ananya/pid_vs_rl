"""The shared simulator with a damaged LM 50: a full 3x3 inertia tensor, swapped in at an onset step (Phase 2).

What it is
- A small subclass of Elkins et al.'s simulator (common/envs/ADCS_gym_cont.py, MIT License), so the original file stays
  untouched and both simulator fixes (the 1/2 in eq. 9, the quaternion rate in the observation) carry over.
- Only two things change:
    _getOmegaDot: the same Euler equation, omega_dot = I^-1 (torque + (I omega) x omega), without assuming I is diagonal
                  (lopsided wing damage adds off-diagonal terms)
    self.I:       the damaged satellite's 3x3 tensor (a bank satellite or one of the 6 test cases) instead of the 3 diagonal numbers
- onset_step stays 0 (damaged from the start of the slew, decided 2026-12-25); it is kept in case mid-slew damage is ever wanted.

Used by: train_td3_damage.py, tune_pid_gains_robust.py, compare_phase2_by_angle.py (all in this folder).
"""
import numpy as np
from numba import jit

from common.envs.ADCS_gym_cont import AttitudeControlEnv


class BreakageEnv(AttitudeControlEnv):
    def __init__(self, I_damaged, onset_step=0, torque_scale=0.5, steps=500):
        super().__init__(torque_scale=torque_scale, steps=steps)
        self.I_nominal = np.diag(self.I)                # --- the undamaged LM 50, as a 3x3 tensor
        self.I_damaged = np.asarray(I_damaged, float)   # --- the damaged LM 50 (a bank satellite or a test case)
        self.onset_step = onset_step                    # --- 0 = already damaged when the slew starts

    @staticmethod
    @jit(nopython=True)
    def _getOmegaDot(omega, torque, I):                 # --- same Euler equation, without assuming I is diagonal
        Iw = np.dot(I, omega)
        return np.linalg.solve(I, torque + np.cross(Iw, omega))

    def reset(self, init_quat=None):
        obs = super().reset(init_quat)
        self.I = self.I_damaged if self.onset_step == 0 else self.I_nominal
        return obs

    def step(self, action):
        if self.onset_step and self.nsteps == self.onset_step:
            self.I = self.I_damaged                     # --- the break: the spin carries on, the inertia changes
        return super().step(action)
