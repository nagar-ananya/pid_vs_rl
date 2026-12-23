'''
3d pid for the LM 50 spacecraft, using the rl env (same spacecraft + physics as the td3 agent)
moved out of pid.ipynb; the notebook imports this and runs the tuning + plots
'''
import numpy as np;

from common.envs.ADCS_gym_cont import AttitudeControlEnv # --- the rl env: same spacecraft + physics that the td3 agent was trained on

# --- the spacecraft
# lockheed martin LM 50 satellite bus (same as the rl code)
env = AttitudeControlEnv(torque_scale=0.5, steps=500)
i_sc = env.I # --- [0.872, 0.115, 0.797] kg*m^2; one inertia per axis (x, y, z) instead of one number

max_torque = env.torque_scale # --- 0.5 Nm per axis; the rl action (-1 to 1) gets multiplied by this
duty = env.frameskip_num + 1 # --- 21; the env applies the torque for 1 integration step, then coasts for 20

# start 90 degrees off the desired orientation (the rl was trained on 30-150 deg slews, so 90 is right in the middle)
theta0_angle = np.deg2rad(90)
theta0_axis = np.array([1, 1, 1]) / np.sqrt(3) # --- rotate about a diagonal axis so all 3 axes have to work; otherwise the unused axes' gains never get tuned
theta0 = np.append(theta0_axis * np.sin(theta0_angle/2), np.cos(theta0_angle/2)) # --- axis-angle -> quaternion [q1, q2, q3, q4]

dt = duty * env.h # --- 21 * 1/240 = 0.0875 s; the controller only gets to act once per env step
t = np.arange(0, env.max_episode_steps) * dt # --- 500 steps = 43.75 s

settling_time_limit = 20.0 # --- NEED to pick new limits for the LM 50; 5 s isn't physically possible for this bigger spacecraft
overshoot_limit = 2.0
w1, w2, w3 = 1, 1, 1

# --- the dynamics
# the env does the physics now (rk4 + euler's rotation equations, compiled with numba), so derivatives() and rk4_step() are gone

# --- the simulation

def run_sim(k1, k2, ki):
    obs = env.reset(theta0) # --- same starting error every run (like theta0 in 1d)
    z = np.zeros(3)
    done = False
    err_list, theta_list, omega_list, torque_list, z_list = [], [], [], [], []

    while not done:
        # --- read the state from the observation (the numbers the env hands the controller every step)
        theta = 2 * obs[1:4] * np.sign(obs[0]) # --- angle error per axis (x, y, z); 2*q = angle for small angles. sign(q4) -> take the short way round
        omega = obs[8:11] # --- angular velocity per axis (rad/s)
        err = 2 * np.arccos(min(abs(obs[0]), 1.0)) # --- total pointing error (rad); one number, like theta was in 1d

        # --- pid control law (eq 7); same as 1d but theta, omega, z and the gains are all 3-vectors now
        torque_cmd = -k1*theta - k2*omega - ki*z

        # --- turn the torque into an rl action
        # the env applies action*max_torque for only 1 of every 21 integration steps, so the average torque is action*max_torque/21
        # -> to get an average torque of torque_cmd: action = torque_cmd*21/max_torque
        action = np.clip(torque_cmd * duty / max_torque, -1, 1) # --- the rl agent's actions get clipped to +-1 too = same torque limits
        torque = action * max_torque # --- the torque the env actually applies (Nm)

        err_list.append(err)
        theta_list.append(theta)
        omega_list.append(omega)
        torque_list.append(torque)
        z_list.append(z)

        obs, _, done, _ = env.step(action) # --- replaces rk4_step; we ignore the reward, that's only for the rl
        z = z + theta * dt # --- the env doesn't know about the integral term, so we integrate it ourselves

    spun_out = np.linalg.norm(env.omega) > env.max_ang_velo # --- no reaction wheel in the env; instead the episode ends early if it spins faster than 0.5 rad/s

    err_arr = np.array(err_list)
    theta_arr = np.array(theta_list)
    torque_arr = np.array(torque_list)
    z_arr = np.array(z_list)

    # --- settling time (same as 1d, but on the total pointing error)
    tolerance = 0.02 * theta0_angle
    outside = np.flatnonzero(err_arr > tolerance) # ---  creates an array every time the error is beyond tolerance

    if spun_out or outside[-1] == len(err_arr) - 1: # --- if it spun out or the last step is outside the tolerance, then it never settled
        ts = np.inf
    else:
        ts = t[outside[-1] + 1] # --- the time step after the last time it was outside the tolerance

    # --- overshoot
    # --- the total error is never negative, so measure along the starting rotation axis instead:
    # it starts positive, and going negative = going past the target (same idea as theta going below 0 in 1d)
    theta_along = theta_arr @ theta0_axis
    os = max(0.0, -np.rad2deg(theta_along.min()))
    # root mean square torque to find the average torque applied to the system
    rms_torque = np.sqrt(np.mean(torque_arr**2))

    cost = w1*ts + w2*os + w3*rms_torque

    return err_arr, theta_arr, np.array(omega_list), torque_arr, z_arr, ts, os, cost

# --- starting estimates from eq 15-18, zeta = 0.7

def eq_gains ():

    zeta = 0.7 # LOOK INTO THIS

    wn = 4.0 / (zeta * settling_time_limit) # --- eq 15 still applies; let p be 5x greater than dominant poles

    p = 5 * wn * zeta # -- why are the dominant poles at wn * zeta? because the settling time is defined as 4/(zeta*wn) for a second order system, so we want the dominant poles to be at wn * zeta to achieve the desired settling time

    k1_0 = i_sc * (wn**2 + 2*zeta*wn*p) # --- eq 16; i_sc is a 3-vector now, so k1_0 is too (one gain per axis)
    k2_0 = i_sc * (2*zeta*wn + p) # --- eq 17
    ki_0 = i_sc * wn**2 * p # --- eq 18

    return k1_0, k2_0, ki_0

# --- grid search; perform the tuning

def valid_gain_finder ():

    k1_0, k2_0, ki_0 = eq_gains()

    best_cost, best_gain = np.inf, None

    # --- using geometric spacing to search for gains over a wide range b/c we have predictions from eq 15-18,
    # but we want to explore a wide range of gains to find the best one
    # --- k1_0 is a 3-vector, so geomspace gives 8 rows of 3; each row scales all 3 axes by the same factor -> still only 3 knobs like 1d
    for k1 in np.geomspace(k1_0/10, k1_0*10, 8): # --- trying to minimize run time but also tune it right
        for k2 in np.geomspace(k2_0/10, k2_0*10, 8):
            for ki in np.geomspace(ki_0/10, ki_0*10, 8):
                _, _, _, _, _, ts, os, cost = run_sim(k1, k2, ki)
                # --- we don't care about the error, theta, omega, torque histories yet
                if cost < best_cost:
                    best_cost = cost
                    best_gain = (k1, k2, ki)
                    # print(f"New best gain: {best_gain} with cost: {best_cost:.4f}, ts: {ts:.4f}, os: {os:.4f}")

    # --- we want to zoom in more
    k1_c, k2_c, ki_c = best_gain
    best_cost = np.inf # --- if nothing works out, keep in the og winner

    for k1 in np.linspace(k1_c*0.6, k1_c*1.8, 8):
        for k2 in np.linspace(k2_c*0.6, k2_c*1.8, 8):
            for ki in np.linspace(ki_c*0.6, ki_c*1.8, 8):
                _, _, _, _, _, ts, os, cost = run_sim(k1, k2, ki)
                if cost < best_cost:
                    # --- NEED to make sure requirements are met cuz this is the final tuning
                    if ts <= settling_time_limit and os <= overshoot_limit:
                        best_cost = cost
                        best_gain = (k1, k2, ki)                        
                        # print(f"New best gain: {best_gain} with cost: {best_cost:.4f}, ts: {ts:.4f}, os: {os:.4f}")

    return best_gain
