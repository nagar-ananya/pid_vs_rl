# Case 6: a short, fixed retraining test (Phase 1a, 2026-12-29)

**Question:** the Phase 0 TD3 agent already passes the bar on case 6 (whole wing lost), so the real script retrains nothing. Does a short retraining help it anyway?

**Answer:** no. Forced to train for 300 episodes, it got much worse: from 864/900 successes on the 900 test slews to **0/900**. It went up and down along the way, and the 300th episode landed in a deep dip.

## What was run

- **Satellite:** case 6 (whole wing lost). TD3 started from the Phase 0 agent (`rl/trained_models/td3_10000ep_spinfix_buf5e5/best_*.dat`). The PID got nothing (Phase 1a).
- **Training:** a scratch-test copy of `inertia_breakage/scripts/train_td3_phase1.py` (`/private/tmp/claude-501/s/472054379555/scratchpad/case6_retrain/train_td3_phase1_case6_fixed.py`). It differs from the real script in four ways:
  - it doesn't stop at episode 0 when the agent already passes;
  - it doesn't stop when it passes the bar;
  - it saves the actor at every check (`ep50_actor.dat` … `ep300_actor.dat`);
  - it confirms the **final** agent, not the best one.
- Everything else is the same as the real script:
  - the Phase 0 settings: learning rate 3e-4, exploration noise 0.1, buffer 500,000, the spin warning;
  - 50 warm-up episodes that only fill the buffer, with no learning;
  - a check every 50 episodes on the same 50 slews (`val_starts[:50]`);
  - the final check on 50 other slews (`val_starts[50:100]`).
- **Budget:** 300 episodes, which is 3.5 h of simulated flight and 6.8 min of computer time.
- **Test:** the final agent flew the 900 slews (30°–150° × the same 100 axes) with `compare_phase1a_by_angle.py 6 <final_actor.dat> after300ep`, alongside the fixed PID.

## Files here

- `2026-12-29_190853_train_td3_phase1_case6_whole_wing_lost_fixed300ep/`: the training run.
  - `log.txt`: the printed checks.
  - `summary.json`: the run summary.
  - `best_*.dat` (episode 100), `final_*.dat` (episode 300) and `ep{50…300}_actor.dat`: the saved agents.
  - `tensorboard/`: the training curves.
- `2026-12-29_191552_compare_phase1a_case6_whole_wing_lost_after300ep/`: the 900-slew test of the final agent.
  - `compare_by_angle.npz`
  - `log.txt`
- The "before" run it's compared with: `../2026-12-29_182842_compare_phase1_case6_whole_wing_lost_before/`.

## 1. The training checks (50 slews each, on the damaged satellite)

| Episode | Within 0.25° | Spin-outs | Mean closest angle | Mean reward | Note |
|---|---|---|---|---|---|
| 0 | 50/50 | 0 | 0.18° | 2,989 | the Phase 0 agent, unchanged: passes the bar |
| 50 | 50/50 | 0 | 0.18° | 2,989 | same agent (warm-up only, no learning yet) |
| 100 | 48/50 | 2 | 5.84° | 3,038 | highest reward, so saved as "best" |
| 150 | 48/50 | 2 | 4.40° | 2,868 | |
| 200 | 49/50 | 1 | 2.48° | 2,599 | passes the bar again |
| 250 | 39/50 | 0 | 1.09° | 2,068 | |
| 300 | **0/50** | 1 | 6.38° | 187 | final agent |

- Final agent on the 50 check slews (`val_starts[50:100]`): 0/50 within 0.25°, 2 spin-outs. **FAIL.**
- The mean closest angle includes the spin-outs, so a single spin-out pushes it up a lot. The "within 0.25°" column is the clearer one.

## 2. The 900 test slews: before and after

| Metric | TD3 before (Phase 0 agent) | TD3 after 300 episodes | PID (fixed, for reference) |
|---|---|---|---|
| Success (within 0.25°, no spin-out) | 864/900 | **0/900** | 900/900 |
| Spin-outs | 24 | **94** | 0 |
| Final error, median (no spin-outs) | 0.209° | 0.276° | 0.005° |
| Settling time to 0.25°, median | 17.8 s | never gets inside 0.25° | 26.8 s |
| RMS torque, median | 0.149 N·m | 0.178 N·m | 0.090 N·m |

| Spin-outs by angle | 30° | 45° | 60° | 75° | 90° | 105° | 120° | 135° | 150° |
|---|---|---|---|---|---|---|---|---|---|
| TD3 before | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 8 | 13 |
| TD3 after | 0 | 0 | 0 | 3 | 10 | 15 | 18 | 23 | 25 |

- After retraining, TD3 stops pushing just outside the band: 699 of its 806 slews without a spin-out end exactly 0.276° off. Another 106 end more than 1° off.
- The PID is the same in both files (same gains, same satellite).

## 3. What it shows

1. **Retraining a working agent can break it.** The agent already handled case 6. Training it more made it fail every slew and spin out four times as often.
2. **It didn't break all at once; it went up and down.** It was still 48–49/50 at episodes 100–200 (and passed the bar at 200), then fell to 39/50 and 0/50. The warm-up tests (T8–T10) went up and down the same way, and the Phase 0 run peaked at episode 5,050 and was worse by 10,000. So TD3 training on this task is unstable, damaged satellite or not.
3. **With a fixed budget, the result depends on where you stop.** Stopping at 200 would have given a passing agent; stopping at 300 gave a broken one. This is why the real script has two rules:
   - retrain only until the agent passes the bar;
   - keep the best agent seen.
   With those rules, case 6 uses the unchanged Phase 0 agent.
4. **"Best by reward" isn't always the best agent.** The highest reward was at episode 100 (3,038), which had 2 spin-outs. The unchanged agent (2,989) had 0 spin-outs and 50/50. Reward ranks agents slightly differently from the pass bar.
5. **For the paper:** retraining isn't automatically good. A retraining plan needs a stopping rule and a check before the new agent is used. On a real satellite, that means testing the retrained agent before switching to it. This is an honest finding to report. It fits the Phase 2 story too, where training also collapsed after doing well.

## 4. Limits of this test

- One run, one seed, one case.
- A scratch copy, not the real script (the four differences are listed above).
- The checks use only 50 slews, so they are coarse.
- In T10, a dip later recovered (0/4 → 46/4), so 300 episodes may simply have ended in a dip. A longer run might recover.
- Learning rate: retraining used the Phase 0 learning rate (3e-4). Retraining often uses a smaller one to change the agent more gently. Not tested.
- Only the final agent flew the 900 slews. The episode-100 and episode-200 agents are saved here but weren't tested on them.
