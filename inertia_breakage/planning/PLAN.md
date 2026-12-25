# Inertia Breakage Plan (LM 50)

*Status, 2026-12-25: decisions made, nothing trained yet.*
- *The paper has two parts: **Phase 0** (no breakage; the existing comparison, redone after the simulator fixes) and **Phase 2** (both controllers prepared on the ground for breakage).*
- *Phase 1 (testing the unprepared controllers on damaged satellites) was **dropped** the same day: testing collisions on controllers that weren't prepared for them isn't logical.*
- *The 6 test cases are stored in `cases.json`, with diagrams in `diagrams/`.*
- *2026-12-25: the planning files (this plan, `cases.json`, `diagrams/`, `lm50_damage_cases.py`) moved to `inertia_breakage/planning/`; the experiment code goes in `inertia_breakage/` itself.*
- *2026-12-25: the model split (8.3) and the bank code (8.4) are in the project and checked. The bank has been run: `inertia_breakage/data/` (the same files as the scratch tests).*
- *TD3 trains on the M4 laptop; the PID is tuned on this laptop (8.12).*
- *2026-12-25: 5 of the 7 Phase 2 scripts are written and checked (8.2, 8.5–8.7, 8.9); the two table scripts (8.10) are not written yet. The memory is now RL Zoo's HistoryWrapper (8.5).*
- *Both simulator fixes are made and checked (Section 6.1): the missing ½ (made by you) and the quaternion rate in the observation.*
- *No controller has been re-tuned, retrained or run on a damaged satellite.*

---

## The Two Phases at a Glance

| | Phase 0: No Breakage | Phase 2: Prepared on the Ground |
|---|---|---|
| **Question** | How do the PID and TD3 compare on the undamaged satellite? | If both are prepared before launch for wing damage, which copes better after a debris hit? |
| **PID** | Tuned as before: 5 slews on the undamaged satellite | Robust PID: the same tuning, over 5 damaged satellites × 5 slews |
| **TD3** | Trained as before: 10,000 episodes on the undamaged satellite, 11 inputs | Trained on 10,000 damaged satellites (one per episode), with a memory of the last 5 steps (70 inputs) |
| **How they're made** | The existing `scripts/tune_pid_gains_5slew.py` and `rl/train_notebook_td3.ipynb` | Copies of those two, changed only where Section 8 lists. Trained and tuned from scratch |
| **Test** | 9 angles × 100 axes (900 slews), undamaged | The same 900 slews, on the undamaged satellite + the 6 cases |
| **Files** | Top-level `scripts/`, `rl/`, `results/` | Everything inside `inertia_breakage/`, so Phase 0 stays untouched |
| **Computer time** | About 3 h (mostly TD3 training) | About 5 h (mostly TD3 training) |

Both phases use the fixed simulator (Section 6.1), so all numbers are re-made. Part A (Sections 1–5) describes the satellite and the damage. Part B (Section 6) is the Phase 0 redo. Part C (Sections 7–9) is Phase 2.

---

## 0. Decisions

| # | Decision | Choice |
|---|---|---|
| D1 | How to model the breakage | B: cut real pieces off a model of the LM 50 and compute the new inertia (Section 2) |
| D2 | The 6 test cases | **Decided:** cases 1–4 as proposed; case 5 = both wing tips clipped; case 6 = whole wing lost; the bent wing dropped |
| D3 | Sizes inside each case | As in Section 3 |
| D4 | Off-diagonal inertia terms | Full 3×3 tensor in the simulator (Section 8.2). Case 1 and many training satellites have them |
| D5 | When the damage happens | **Decided:** before the slew starts (see D15) |
| D6 | Push from the impact itself | Ignored |
| D7 | "Still operable" rule | **Decided:** bus intact and at least 50% of the solar array kept |
| D8 | Test slews | The same 9 angles × 100 axes (seed 0) as Phase 0 |
| D9 | The missing ½ | **Decided:** fix it now, before Phase 0 is redone and before Phase 2. The quaternion-rate fix is already made (Section 6.1) |
| D10 | Where the breakage code and results live | Inside `inertia_breakage/` |
| D11 | How RL gets its chance after the damage | **Decided:** prepared on the ground; nothing retrained in space (Section 7.2) |
| D12 | TD3's memory length k | **Decided:** 5, following Retagne et al. (Section 7.3). 70 inputs |
| D13 | The damage family (the training satellites) | **Decided:** the 4 types, ranges and shares in Section 8.4, 20% undamaged |
| D14 | Test damage inside or outside training | **Decided:** inside. The training satellites include the same kinds of damage as the 6 cases, but never the 6 cases themselves (Section 7.4) |
| D15 | When the damage happens during training | **Decided:** from the start of each episode |
| D16 | Training length | **Decided:** 10,000 episodes, then check the validation curve |
| D17 | Random seeds | **Decided:** 1 training run |
| D18 | Extra runs | **Decided:** none. Exactly one tuning and one training per phase |
| D19 | Which saved TD3 is used | **Decided:** the final model, in both phases |
| D20 | Robust PID's tuning satellites | **Decided:** A: 5 satellites × 5 slews = 25 runs per gain set |
| D21 | Robust PID's knobs | **Decided:** the same 3 factors as before |

D1, D3, D4, D6, D8 and D10 are the recommendations, carried over from the earlier plan. You haven't changed them; say if you want any of them different.

---

# Part A: The Satellite and the Damage

## 1. The Satellite Model

![Undamaged LM 50 model](diagrams/case_0_undamaged.png)

**Shape:** a box bus with two flat solar wings along +y and −y, the wing faces pointing along x.
- **Source:** Fig. 3 of Elkins et al. (IAC 2020, "Simulation rendering of the LM50 spacecraft model"), the published paper behind the simulator. Elkins' Blender render (`detumble_gif.gif`) shows the same model.
- The paper shows the shape but gives **no dimensions**. The proportions below are estimated by eye from the figure: each wing is about 6 bus-widths long and about 0.6 of the bus height.

**Inertia:** the simulator's diagonal [0.872, 0.115, 0.797] kg·m², the "model of the Lockheed Martin LM50 satellite bus" in Elkins et al. The model's sizes and masses are **solved so that its inertia equals these numbers exactly**:

| Part | Size (x × y × z) | Mass (model) |
|---|---|---|
| Bus (solid box) | 20 × 20 × 42 cm | 5.99 kg |
| Each wing (3 hinged panels) | 2 cm × 120 cm × 25.3 cm | 0.62 kg (2.0 kg/m²) |
| Whole satellite | 260 cm tip to tip | 7.23 kg |

- The bus width, 20 cm, is the one free choice. It is about the width of the 12U LM 50 bus (8 in).
- **Mass doesn't matter here:** the simulator only uses the inertia, never the mass. The model's 7.2 kg is lighter than a real LM 50 (Lockheed lists 20–60 kg for the 12U version), because a uniform box spreads its mass further out than a real, center-heavy satellite.
- **The key fact for every case:** the wings hold 97% of the satellite's mass spread along y, so they set **Ixx and Izz**. **Iyy**, the light axis, comes almost entirely (94%) from the bus. So damage to a wing changes Ixx and Izz a lot, and Iyy hardly at all.
- **The cases don't depend much on the estimated proportions.** I recomputed every case with 27 different shapes (bus width 15/20/25 cm × wing length 5/6/7 bus-widths × wing height 0.5/0.6/0.7 of the bus). Each case's inertia changes moved by at most about 1.5 percentage points (e.g. case 3: Ixx −29.9% to −30.2%).

**Axes:** x points out of the wing faces (the thin direction), y along the wings, z up the bus. The reaction wheels and sensors are fixed to the bus, so the controllers keep working in these bus axes after any damage.

---

## 2. Two Ways to Model the Breakage

| | A: The outline's approach | B: Geometry-based (chosen) |
|---|---|---|
| **Idea** | Multiply each diagonal inertia value by a fraction r: one axis, two axes or all three, from 90% down to 30% | Cut a real piece off the LM 50 model, then work out the new mass, center of mass and full inertia |
| **What it gives** | 3 numbers per case | A full 3×3 tensor per case, plus how much mass and solar array is lost |
| **Ties to a real collision?** | No. "Iyy to 30%" can't come from any wing damage, since Iyy is set by the bus | Yes. Every case is a picture of a specific hit |
| **Off-diagonal terms** | None; the simulator stays unchanged | Lopsided damage creates them (case 1, and many training satellites), so the simulator needs a small change (Section 8.2) |
| **Explaining it in the paper** | Abstract | Each case has a diagram and a plain description |

**B** is what the cases are for (specific collisions), and every number traces back to a picture. Phase 2's training satellites (Section 8.4) are built the same way, with random sizes.

---

## 3. The 6 Test Cases

![All 6 cases](diagrams/all_cases_overview.png)

Each damaged wing is drawn from the front, looking at the wing faces. Red hatching is the part that is lost.

| Case | Type of damage | What changes | Ixx | Iyy | Izz | Largest off-diagonal | Center of mass moves | Solar array kept |
|---|---|---|---|---|---|---|---|---|
| 1 | Glancing hit at the tip | Top outer corner sheared off one wing (triangle) | −6.5% | −0.3% | −7.1% | 0.0039 (3.4% of Iyy) | 6 mm | 97% |
| 2 | Penetration | Rectangular hole punched through one wing, 50–70% of the way out | −4.8% | −0.1% | −5.2% | 0 | 7 mm | 95% |
| 3 | Panel separation | The outermost of the wing's 3 panels breaks off at its hinge | −30.0% | −1.0% | −32.7% | 0 | 32 mm | 83% |
| 4 | Wing snapped | The outer half of one wing is gone | −38.4% | −1.4% | −41.8% | 0 | 45 mm | 75% |
| 5 | Debris cloud | The top outer corner sheared off **both** wings (case 1's triangle on each) | −12.9% | −0.5% | −14.0% | 0 | 1 mm | 94% |
| 6 | Wing torn off | One whole wing gone | −47.1% | −2.9% | −51.1% | 0 | 66 mm | 50% |

*Inertia changes are about the new center of mass, in the bus axes. Each case's full tensor is in `cases.json`.*

**What the set covers:**
- **Severity:** three smaller cases (about 5–14% on x and z: cases 1, 2 and 5) and three large ones (about 30–50%: cases 3, 4 and 6). No case changes the light y axis by more than 3%, because Iyy comes from the bus.
- **Location matters as much as size:** case 2 removes more solar array than case 1 (5% vs 3%) but changes the inertia less, because it is closer to the bus.
- **Lopsided vs not:** only case 1 adds an off-diagonal term (3.4% of Iyy; its principal axes turn 0.4°). Cases 2, 3, 4 and 6 are symmetric top to bottom, and case 5 is symmetric left to right, so their inertia stays diagonal.
- **One wing vs both:** case 5 is case 1 on both wings. It roughly doubles the inertia change, while the center of mass barely moves (1 mm vs 6 mm).
- **All on the wings, on purpose:** the bus holds the computer, reaction wheels, sensors and battery, so a hit there would likely end the mission. The wings are also 88% of the satellite's area seen from the front, so most hits land on them.

### Case 1: Wing-tip corner clipped
![Case 1](diagrams/case_1_tip_corner_clipped.png)
A glancing hit shears off the top outer corner of one wing: a triangle along the last quarter of the top edge and down half of the tip.

### Case 2: Rectangular hole punched through a wing
![Case 2](diagrams/case_2_hole_punched.png)
Debris punches straight through one wing. A 24 × 13 cm rectangle in the middle of its height, between 50% and 70% of the way out, is knocked out.

### Case 3: Outer panel lost
![Case 3](diagrams/case_3_outer_panel_lost.png)
A hit on the outermost panel breaks its hinge, and the whole panel floats away: a full-height rectangle, the outer third of the wing.

### Case 4: Half a wing lost
![Case 4](diagrams/case_4_half_wing_lost.png)
One wing snaps at mid-span, and its outer half is gone.

### Case 5: Both wing tips clipped
![Case 5](diagrams/case_5_both_tips_clipped.png)
Fragments from one debris cloud shear the top outer corner off both wings: case 1's triangle, on each wing.

### Case 6: Whole wing lost
![Case 6](diagrams/case_6_whole_wing_lost.png)
A large hit tears one whole wing off at its root. Half of the solar array is gone, so the satellite runs at reduced power.

### Dropped (2026-12-25): Wing bent 20° at its hinge
It was the only case that changed the light axis (Iyy +28%) and the only one with a large off-diagonal term (74% of Iyy). Without it, **no case tests the y axis**, where TD3's spin-outs happened. The code still supports it (`bend_deg` in `lm50_damage_cases.py`) if you want it back.

---

## 4. "Still Operable": the Rules Used

A case (and every training satellite) only counts if, after the hit:
- **The bus is intact:** computer, reaction wheels, sensors and battery all still work, so the controllers can still sense and push.
- **At least 50% of the solar array is left** (test cases: 50–97%). Your call (2026-12-25): losing a whole wing still counts as operable, at reduced power.
- **The satellite is still rigid:** pieces either leave completely or stay firmly attached.
- **Control is still possible:** the smallest inertia left on any axis is 49% (case 6, Izz). The PID's predicted instability limit is 4% (outline 3.4.8), so none of the cases come close.

---

## 5. When the Damage Happens (Decided: Before the Slew)

The satellite is already damaged when the slew starts from rest (D5), in training and in testing (D15). So the tests use the same 900 slews and the same metric code as Phase 0, and every number compares directly.

The other options, for the record:
- **Mid-slew** would match "a sudden loss mid-run" (outline 2.6), but the metrics would need an "after the break" version and would depend on the onset time.
- **While holding at the target**, nothing happens without an impact push: the satellite is at rest with no torque, so a new inertia changes nothing.

When a piece breaks off without a push, the rest of the satellite keeps spinning at the same rate, and the piece leaves with its own share of the momentum. So in the simulator, a break is just swapping the inertia.

**Impact push (D6):** a real hit also gives the satellite a spin kick. Its size depends on the debris's mass and speed, which we'd have to invent. It is left out, so the results show the effect of the inertia change alone, and the paper states it as a limitation.

---

# Part B: Phase 0 Redo (No Breakage, After the Fixes)

## 6. Phase 0: Re-tune, Retrain, Re-run

The simulator gets two fixes. Both make the code match Elkins et al.'s published equations, so every Phase 0 number has to be re-made. The PID and TD3 are re-tuned and retrained **exactly as before**; only the simulator changed.

### 6.1 The Two Simulator Fixes (`common/envs/ADCS_gym_cont.py`)

| Fix | Where | Change | Status |
|---|---|---|---|
| **Quaternion rate in the observation** | Line 175, in `step()`, after the coasting loop (lines 172–173) and before the observation is built (line 177) | New line: `self.q_error_dot = self._getQDot(self.omega, self.q_error)` | **Done (2026-12-25), checked** |
| **The missing ½** | Line 86, in `_getQDot` | `qdot = np.append(v, s)` → `qdot = 0.5 * np.append(v, s)` | **Done (2026-12-25, by you), checked** |

**The quaternion rate.**
- **What was wrong:** Elkins et al. define the observation as {q_e, q̇_e, ω} (eq. 11, p. 5). The code set q̇_e to 0 at reset (line 253) and never updated it, so 4 of the 11 numbers were always 0.
- **What the new line does:** it fills those 4 numbers with q̇_e, using Elkins' own eq. 9 function. It picks up the ½ fix automatically: its size is now exactly half the spin, as eq. 9 says.
- **Checked:**
  - the satellite's motion is bit-identical to the old code (0 difference over a full run);
  - the 4 slots equal `_getQDot` exactly;
  - the PID's results on all 5 tuning slews are identical, because it never reads those 4 numbers.
- **What it changes:** only TD3's inputs. The old TD3 was trained with zeros there, so its old results can't be reproduced with the current simulator (they can from git commit `93fbfce`). It is retrained anyway, for the ½.
- **Expect little change in performance:** q̇_e is calculated exactly from q_e and ω, which TD3 already sees. The reason for the fix is that the code now matches the published method.

**The missing ½.**
- **What was wrong:** eq. 9 is q̇ = ½·Ω(ω)·q. The code left out the ½, so the attitude turned twice as fast as the spin implies.
- **Checked:** on a 150° slew about x with a steady push, the spin adds up to 28° in the first 6 s, and the error now drops 28° (56° before the fix).
- **After the fix, the satellite turns half as fast as now:**
  - A full-torque 150° slew about x will need at least about 19.6 s instead of 13.9 s.
  - That still fits the 30 s settling limit and the 43.75 s episode, with less room to spare.
  - The peak spin of that fastest slew is about 0.27 rad/s, under the 0.5 rad/s spin-out limit.
- **Comments that become outdated:** `pid/pid_sim.py` line 42 (the 13.9 s) and `scripts/tune_pid_gains_5slew.py` line 103 ("the simulator's missing 1/2 doubles k1 and ki").

### 6.2 Re-tune the PID (As Before)

- Run `.venv/bin/python scripts/tune_pid_gains_5slew.py` from `simulation/` (about 14 min on 8 cores: the 2026-12-23 run's log shows 840 s).
- It writes `results/<time stamp>_tune_pid_gains_5slew/pid_gains.npy`. The comparison script picks up the newest one automatically.
- **Check:** `log.txt` shows all 5 tuning slews meet the limits (settling ≤ 30 s, overshoot ≤ 2°).

### 6.3 Retrain TD3 (As Before)

- Make a new folder, `rl/trained_models/td3_10000ep_fixed/`. Copy `rl/train_notebook_td3.ipynb` into it as `td3_run.ipynb`, the way the first run was done.
- From that folder, run:
  `caffeinate -i ../../../.venv/bin/jupyter nbconvert --to notebook --execute td3_run.ipynb --output td3_run_executed.ipynb --ExecutePreprocessor.timeout=-1`
  - `caffeinate` keeps the Mac awake.
  - `timeout=-1` stops nbconvert giving up on the 3-hour training cell.
  - It takes about 2 h 45 min.
- It writes the final actor `20200515_run3_cont.dat` (the model used, D19), its critics, `best_*.dat` and `log/` into that folder.
- The old `td3_10000ep/` folder stays as the record of the pre-fix run.
- **Check (D16):** the validation curve. The notebook prints the mean reward over 10 test slews every 10 episodes and logs it to `log/`. It should rise and level off.

### 6.4 Re-run the Comparison and Tables

1. **Point the comparison at the new model.** In `scripts/compare_pid_td3_by_angle.py`, change line 37 to `MODEL = ROOT / "rl/trained_models/td3_10000ep_fixed/20200515_run3_cont.dat"`.
2. **Run it** (about 7 min), then run `scripts/make_tables_by_angle.py`.
3. **Update the documents from the new numbers:**
   - `docs/pid_vs_rl_analysis_obj_wout_breakage.md`
   - `docs/logic_walkthrough.md`: the numbers, and the "4 numbers that are always 0" text
   - the outline and the method log
4. **The other scripts:** six more scripts have the old model path in their `MODEL` line (the trace, peak-error, come-to-rest and JSON-export scripts, and the 100-random-slews comparison). Change that one line only in the ones you re-run.

---

# Part C: Phase 2, Both Prepared on the Ground

## 7. Phase 2 Explained

### 7.1 The Question

**If engineers know before launch that debris can damage the wings, and prepare each controller for it on the ground, which kind of preparation works better?**

- Both controllers get **the same knowledge**: the same family of possible wing damage (Section 8.4).
- Both are prepared **once, on the ground**, then frozen. Neither is retrained or re-tuned after the hit.
- Both are then flown on **the same tests**: the 6 cases and the undamaged satellite, each on the same 900 slews as Phase 0.
- **Neither ever sees the 6 test cases** during preparation (Section 7.4).

### 7.2 Why Not Retrain in Space

- **It takes too long.** A 10,000-episode training run took 2 h 45 min on a laptop CPU. A satellite's flight computer is far slower, and meanwhile the satellite would keep flying with a controller designed for the undamaged satellite.
- **It would favour the PID, not RL.** Retraining needs a simulator of the *damaged* satellite, which means knowing its new inertia. Once you know that, the PID can be fixed instantly: its gains are proportional to the inertia, so you just rescale them.
- **Learning on the real satellite instead** would take 10,000 × 43.75 s ≈ 5 days of real slews, starting from a satellite that is already damaged.

So the fair way to give RL its chance is to let it prepare **before** launch, as the PID's designers also could.

### 7.3 What "Prepared" Means for TD3: Many Damaged Satellites, Plus a Short Memory

**Training on many damaged satellites.** Every training episode flies a different satellite from a bank of random wing damage (Section 8.4); 20% of them are undamaged. Everything else is as in Phase 0: the same reward, network layers, settings and 10,000 episodes. Only the satellites and the inputs change.

**The memory.** The agent sees its last 5 observations and the last 5 pushes it made (k = 5), not only the current snapshot.

**Why the memory matters.** One snapshot (attitude and spin) says nothing about the inertia: a damaged and an undamaged satellite can be in exactly the same state. What differs is **how they respond to a push**. The same torque turns a lighter satellite faster:

| Satellite | Spin added by one full push (x / y / z, °/s) |
|---|---|
| Undamaged | 0.137 / 1.038 / 0.150 |
| Case 1, tip corner clipped | 0.146 / 1.041 / 0.161 |
| Case 2, hole punched | 0.144 / 1.039 / 0.158 |
| Case 3, outer panel lost | 0.196 / 1.048 / 0.222 |
| Case 4, half a wing lost | 0.222 / 1.053 / 0.258 |
| Case 5, both tips clipped | 0.157 / 1.044 / 0.174 |
| Case 6, whole wing lost | 0.259 / 1.069 / 0.306 |

*One full push = 0.5 N·m for one integration step (1/240 s): spin added = 0.5 × (1/240) ÷ inertia. This is the spin itself, so it doesn't depend on the ½ fix.*

- After losing a whole wing, the same push adds about twice as much spin about x and z. Two observations in a row, plus the push between them, show this.
- y hardly changes in any case (1.038 → 1.069 at most), matching Section 1: the bus sets Iyy.
- So after its first few pushes, a trained agent can in principle tell how damaged the satellite is, and adjust how hard it pushes and when it brakes.

**Why 5 steps (D12).** Retagne et al. stacked past observations *and* actions (their Section 2.5). They say their stacked agent "can make a connection between the force applied and the reaction of the spacecraft over the course of five observations" (Section 4). Five is the only number they give: they didn't list it as a setting or compare other sizes.
- Their setup differed: they varied mass only (10–1,000 kg, a new value each episode), used a 10 s step, and used PPO and SAC, not TD3.
- Their stacked agents did best overall. The agents without stacking "are not able to handle masses between 10 kg and 100 kg".
- Five of our steps cover only 0.44 s. That's enough, because one push and the spin change after it already show the inertia.

**Its weights never change in flight.** It adapts only through what it remembers, which is why no retraining is needed.
- In the literature, training across randomized physics is called **domain randomization** (e.g. Peng et al. 2018).
- Adding memory, so the policy can work out the physics as it flies, is the simplest form of **memory-based meta-RL** (e.g. Duan et al. 2016, "RL²"; survey: Beck et al. 2023).
- *Check these sources before citing them.*

**Why stacked observations, not a recurrent network:** TD3's actor and critics are plain feed-forward networks. Stacking the history into one longer input keeps `rl/td3.py` unchanged; only the first layer gets wider (11 → 70 inputs; the actor goes from 126,003 to 149,603 weights).

### 7.4 How Training Works Without the 6 Test Cases

Training never uses the 6 tensors in `cases.json`. It uses a separate **bank** of random damaged satellites, made before training:

1. **Make the bank** (Section 8.4). For each of 10,000 satellites:
   - pick a type: undamaged 20%, corner clipped 25%, hole 20%, wing broken 35%;
   - pick random sizes, a position and which wing;
   - cut that piece off the LM 50 model with the same code that made the 6 cases;
   - store the new inertia tensor.
2. **Train.** Episode 1 flies bank satellite 1 on a random slew, episode 2 flies satellite 2, and so on. TD3 meets about 2,000–3,500 satellites of each type, every one different.
3. **Watch training** on a separate draw of 200 validation satellites (Section 8.6). These aren't the 6 cases either.
4. **Test.** Only after training, fly the 6 cases and the undamaged satellite on the 900 slews.

**How the test cases relate to the bank (D14, "inside"):**

| Test case | What the bank has instead |
|---|---|
| 1: corner 25% × 50%, top, +y wing | Corners from 5% to 50% of the wing's length and 20% to 100% of its height, top or bottom, either wing |
| 2: hole 50–70% out, middle half of the height | Holes starting 5–90% out, 5–30% of the wing's length long, 10–90% of its height tall, at any height |
| 3: break at 67% of the wing (outer panel) | Breaks anywhere along either wing |
| 4: break at 50% | (the same) |
| 5: case 1's corner on both wings | 30% of the corner draws are on both wings, in every size |
| 6: whole wing lost | Breaks right down to the root, at the bank's edge |

- So TD3 trains on **the same kinds** of damage as the tests, in many sizes and positions, but never on the exact 6.
- A quick trial draw of the bank found that every test case has training satellites within 0.25 percentage points of its inertia. Case 6, at the edge of the family, has the fewest close neighbours.
- **Why this matters:** if training used the 6 cases themselves, a good test score would only show that TD3 memorized 6 satellites. It's like practising with problems of the same kind, then taking an exam with new numbers.
- **The robust PID works the same way:** its 5 tuning satellites come from the bank, not from the test cases.

### 7.5 What "Prepared" Means for the PID: Robust Tuning Over the Same Damage

- **The same grid search as before** (`scripts/tune_pid_gains_5slew.py`: coarse, fine, finest), but each gain set is scored on **5 satellites × the 5 tuning slews = 25 runs**, instead of the 5 slews on the undamaged satellite only (D20).
- The 5 satellites come from the bank: the undamaged one, plus four spread from mild to severe (Section 8.4).
- **The winner** is the gain set with the lowest average cost that also meets the limits (settling ≤ 30 s, overshoot ≤ 2°) on **all 25** runs.
- **The result is still one fixed set of gains.** The PID can't notice the damage. The gains are simply chosen so that it degrades gracefully across the whole range.
- **What tuning can trade:** with fixed gains, a lighter satellite brakes relatively harder, so it creeps in more slowly (outline 3.4.8). Robust tuning can pick slightly different gains, giving up a little speed on the undamaged satellite in exchange for less slowdown on damaged ones.

**Robust, not adaptive.** An adaptive PID would estimate the new inertia in flight and rescale its gains: the PID's version of a memory. It is a bigger design job (an inertia estimator, and choosing when to trust it), so it is left for Limitations and future work. Phase 2 therefore compares:
- learned adaptation (TD3 with memory), against
- a robust fixed design (the PID),
- with the same preparation.

### 7.6 Is It Fair?

| | Robust PID | Prepared TD3 |
|---|---|---|
| Damage seen during preparation | 5 satellites from the bank, 5 slews each | 10,000 satellites from the bank, one per episode, random slews |
| What preparation can change | 3 gain factors | About 150,000 network weights |
| Can it react to the damage in flight? | No: same gains always (only its usual error feedback) | Yes, through its memory of the last 5 steps |
| Cost of preparation | About 70 min on 8 cores (50,600 runs) | About 3 h on the CPU (10,000 episodes, plus validation runs) |
| Sees the 6 test cases? | No | No |
| Changed in space? | No | No |

- **Runs aren't a fair currency.** A grid search and gradient learning use runs very differently. So report both: number of runs and computer time.
- **Same knowledge, different freedom.** Both see the same damage family. TD3 simply has far more to adjust, and can react in flight. That difference is the "RL vs PID" question Phase 2 tests.

### 7.7 What the Comparisons Show

| Comparison | Question it answers |
|---|---|
| **Prepared TD3 vs robust PID, on the 6 cases** | With the same preparation, which method copes better with damage? **The main Phase 2 result** |
| Each prepared controller: the 6 cases vs the undamaged satellite | How much does each still lose to damage, despite preparation? |
| Prepared controllers vs Phase 0, on the undamaged satellite | Did preparing for damage cost normal performance? (outline 4.6) |

| If the tables show… | It means… |
|---|---|
| Prepared TD3 beats the robust PID on the damaged cases | With the same preparation, RL copes better with damage |
| The robust PID matches or beats prepared TD3 | A simple fixed design is enough for this kind of damage; RL's extra freedom doesn't pay off |
| A prepared controller is clearly worse than its Phase 0 version on the undamaged satellite | Preparing for damage cost normal performance (the cost of generality) |
| A controller barely changes from the undamaged satellite to case 6 | It is robust even to the worst case |

Without unprepared controllers on the damaged cases, Phase 2 can't show *how much* preparation helped. It shows how the two prepared controllers compare, and what preparing cost. The outline's Phase 2 hypothesis ("retraining TD3 improves its performance after the breakage") needs rewording to fit (Section 9).

### 7.8 What Happens Next, Step by Step

1. **The simulator fixes** (Section 6.1): done.
2. **Phase 0 redo** (Section 6): re-tune the PID, retrain TD3, check the validation curve, re-run the comparison and tables.
3. **Split the satellite model** into an importable file (8.3). Check that `cases.json` comes out identical. Done 2026-12-25.
4. **Make the damage bank** (8.4), and look at its diagrams next to the 6 test cases. Done 2026-12-25 (the diagrams are not drawn yet).
5. **Write the memory wrapper** (8.5) and check it.
6. **Training smoke test:** 20 episodes (about a minute). Run it twice with the same seed to check the numbers repeat, and time it to estimate the full run.
7. **Phase 2 TD3 training** (8.6): about 3 h. Check the validation curve.
8. **Robust PID** (8.7): first the check run (undamaged satellite only, about 14 min; it must reproduce the new Phase 0 gains exactly), then the real run (about 70 min).
9. **Copy the chosen models** into `inertia_breakage/models/`, with SHA-256 (8.8).
10. **Phase 2 runs** (8.9): both prepared controllers on the undamaged satellite + 6 cases, about 50 min.
11. **Tables and the summary** (8.10), then the analysis files.

Steps 2, 7 and 8 are the long ones. Your plan is to run them on the M4.

---

## 8. Phase 2: Exact Code Changes

Nothing in `pid/`, `rl/`, `scripts/` or `results/` is edited for Phase 2. New files are copies of existing ones, changed only where listed.

### 8.1 Files Phase 2 Adds

```
inertia_breakage/
  planning/                  the planning files, moved here 2026-12-25
    PLAN.md                  this plan
    lm50_damage_cases.py     changed: imports the model from ../lm50_model.py instead of defining it (same output)
    cases.json               the 6 test cases (made by lm50_damage_cases.py)
    diagrams/                one drawing per case, plus the overview
  lm50_model.py              new (added): the satellite model and apply_case, importable (moved out of lm50_damage_cases.py)
  make_damage_bank.py        new (added): the random damaged satellites for training, validation and PID tuning
  data/
    damage_bank.npz          made by make_damage_bank.py
    damage_bank_params.json  made by make_damage_bank.py (each satellite's random choices)
  scripts/
    breakage_env.py          written: the simulator with a damaged satellite
    history_wrapper.py       written (RL Zoo's HistoryWrapper, adapted): TD3's memory
    train_td3_damage.py      written: copy of rl/train_notebook_td3.ipynb, as a script
    tune_pid_gains_robust.py written: copy of scripts/tune_pid_gains_5slew.py
    compare_phase2_by_angle.py        written: copy of scripts/compare_pid_td3_by_angle.py
    make_tables_phase2.py             new: copy of scripts/make_tables_by_angle.py
    make_summary_phase0_phase2.py     new: Phase 0 and Phase 2 side by side
  models/
    td3_prepared_actor.dat (+ critics)   copied in after training (8.8)
    pid_gains_robust.npy                 copied in after tuning (8.8)
  results/                   time-stamped outputs of every run, like the top-level results/
```

`make_damage_bank.py` sits next to `lm50_model.py` (it builds satellites, it doesn't fly them), so it can import the model directly.

### 8.2 The Damaged-Satellite Simulator: `inertia_breakage/scripts/breakage_env.py` (written 2026-12-25, as below)

A small subclass of the shared simulator, so the original file stays untouched:

```python
"""The shared simulator with a damaged LM 50: a full 3x3 inertia tensor, swapped in at an onset step."""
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
```

- **Why it works:** the simulator passes `self._getOmegaDot` and `self.I` into its RK4 step, so overriding these two is enough. The original equation already is ω̇ = I⁻¹(τ + (Iω) × ω); only `np.diag(I)` (which assumes a diagonal) becomes the full tensor.
- **It inherits both simulator fixes** (Section 6.1), because it calls the shared `step()` and `_getQDot`.
- `onset_step` stays 0 (D15). It is kept in case mid-slew damage is ever wanted.
- **Training changes the satellite** by setting `I_damaged` before each episode.
- **PID pitfall:** point the PID at a damaged satellite by replacing its simulator, `ps.env = BreakageEnv(I)`. `run_sim` looks up `env` each time it runs. **Never** change `ps.env.I` in place (e.g. `ps.env.I[:] = ...`): it is the same array as `ps.i_sc`, the inertia the tuning formulas use, so that would silently change them too.

### 8.3 Split the Satellite Model: `inertia_breakage/lm50_model.py` (new)

`lm50_damage_cases.py` runs everything at import (it rewrites `cases.json` and redraws the diagrams), so other scripts can't import its `apply_case` safely. The fix is a move, not a change:

| Lines in `lm50_damage_cases.py` | What they are | Change |
|---|---|---|
| 33–92 | Section 1: the model, the 5 mm wing grid, `wing_cells`, `second_moment`, `inertia_from_S`, and the check against the simulator | Move to `lm50_model.py` |
| 98–100 | `tip_corner` | Move to `lm50_model.py` |
| 132–167 | `apply_case` | Move to `lm50_model.py` |
| (where those were) | — | `from lm50_model import *` at the top, after line 31, with `sys.path.insert(0, str(HERE.parent))` first, since the script now sits in `planning/` and `lm50_model.py` one folder up |
| 103–129 | `CASES` (the 6 test cases) | Stays in `lm50_damage_cases.py` |

`lm50_model.py` gets `import numpy as np` and a short docstring. Nothing in the moved lines changes.

**Done (2026-12-25).** Two small comment edits in `lm50_damage_cases.py`: its docstring's output folder and run command now say `planning/`, and the note under `CASES` now says the bend code is in `apply_case` (`lm50_model.py`) instead of "below". Check 1 in 8.11 passed on a scratch copy: re-running the script gives a byte-identical `cases.json` and byte-identical diagrams.

### 8.4 The Damage Bank: `inertia_breakage/make_damage_bank.py` (new)

One seeded script that draws random wing damage with `apply_case`, using the same physics and rules as the 6 cases.

**The damage family (D13):**

| Type | Share | Random choices | Like test case |
|---|---|---|---|
| Undamaged | 20% | — | (the undamaged test) |
| Corner clipped | 25% | Triangle 5–50% of the wing's length along the edge, 20–100% of its height down the tip; top or bottom corner; +y or −y wing; 30% of these on both wings | 1, 5 |
| Hole | 20% | Starts 5–90% of the way out; 5–30% of the wing's length long; 10–90% of its height tall, at a random height; +y or −y wing | 2 |
| Spanwise break | 35% | Where the wing breaks, drawn so that the inertia lost is spread roughly evenly (below); +y or −y wing | 3, 4, 6 |

- **Why the break isn't drawn evenly along the wing.** The outer part of a wing carries most of its inertia, so where it breaks matters very unevenly:

  | Wing breaks at (fraction of its length kept) | 0% | 25% | 50% | 75% | 95% |
  |---|---|---|---|---|---|
  | Ixx kept | 52.9% | 54.9% | 61.6% | 75.7% | 94.2% |

  Drawn evenly along the wing, half the breaks would land in the 53–62% band. Instead, draw u evenly between 0 and 1 and break at f = (∛((Y0 + L)³ − u·((Y0 + L)³ − Y0³)) − Y0) / L, where L = 1.2 m is the wing length and Y0 = 0.1 m is the root's distance from the center. This spreads the inertia lost roughly evenly.
- **"Still operable" (D7):** every satellite keeps the bus and at least 50% of the array. All these types meet that by construction; the script checks it anyway.
- **One damage per satellite.** Two separate hits on one satellite are left out, for simplicity.

**The code** (in the project since 2026-12-25 as `inertia_breakage/make_damage_bank.py`; run there the same day, giving the same files as the scratch tests). It imports the model from `lm50_model.py` (8.3):

```python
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
```

- **How one satellite is made:** `random_damage` picks the type, then the random sizes, and writes the lost part as a rule ("which wing cells are gone"), the same way the 6 cases are written in `lm50_damage_cases.py`. `apply_case` then cuts those cells off and works out the new inertia tensor.
- **Simple ifs, one per type.** Only one of them matches.
- **Same seed, same bank:** two runs gave byte-identical files. After the move to the project layout, a scratch copy gave the same files again (same SHA-256 as the first test).

**What the test run made** (10,000 training satellites):

| Type | Satellites | Ixx kept |
|---|---|---|
| Undamaged | 1,999 | 100% |
| Corner clipped | 2,489 | 57.0–99.3% |
| Hole | 1,977 | 78.4–99.9% |
| Wing broken | 3,535 | 52.9–100% |

- Iyy never drops below 97.1% kept. Ixx kept has a median of 93.3%.
- 2,246 satellites have off-diagonal terms above 1% of Iyy (up to 6.8%).
- The 10 validation slews keep 100, 95, 89.9, 85.2, 80.4, 74.8, 70.0, 64.9, 59.3 and 55.1% of Ixx. The PID's 5 tuning satellites keep 100, 88, 76, 64 and 53%.
- **How close the bank comes to the test cases:** every case has a training satellite within 0.02 percentage points of its inertia (on x, y and z). Within 2 points there are 952 (case 1), 1,069 (case 2), 255 (case 3), 175 (case 4), 560 (case 5) and 69 (case 6).
  - So the bank never contains the 6 *shapes*, but in inertia (the only thing the controllers feel) it has near-twins of every case. That is what "inside" means (D14).
  - Decided (2026-12-25, the user): keep the near-twins (no gap rule).

**What it saves** in `inertia_breakage/data/`:

| Name | What | Used by |
|---|---|---|
| `train_tensors`, `train_starts` | 10,000 inertia tensors and their slews, one per training episode, in order (seed 1) | TD3 training |
| `train_types`, `val_types` | Each satellite's damage type | Summaries |
| `val_tensors`, `val_starts` | 200 other satellites and their slews (seed 2) | Watching training; checking the robust PID |
| `val10_index` | Which 10 validation satellites the training checks use | TD3 training |
| `pid_tensors` | The robust PID's 5 tuning satellites | Robust PID tuning |
| `damage_bank_params.json` | Every satellite's random choices (side, sizes, positions), readable | The record |

**Diagrams, later:** a spread plot (Ixx kept by type, with the 6 cases marked) and a sheet of example training satellites. They are left out of this first version to keep it simple.

### 8.5 TD3's Memory: `inertia_breakage/scripts/history_wrapper.py` (written 2026-12-25)

**Changed 2026-12-25: the wrapper is now RL Baselines3 Zoo's `HistoryWrapper`** (Raffin 2020, `rl_zoo3/wrappers.py`, MIT License; its copyright notice and license text are kept in the file), instead of new code. You can cite it instead of justifying new code.

- **The stacking is theirs, unchanged:**
  - the input is [5 observations, oldest to newest] then [5 pushes, oldest to newest] = 70 numbers;
  - at a reset the history is zeros, except that the newest slot holds the first observation;
  - each step, the oldest observation and push drop out and the new ones go in at the end.
- **Changed only for this project's older simulator:**
  - it wraps a gym 0.26 env, not a gymnasium one;
  - `reset(init_quat)` passes the starting error on and returns only the observation;
  - `step` returns 4 values.
- **What this changes from the earlier plan (newest first, filled with copies):**
  - The current observation is now the last 11 of the first 55 numbers, not the first 11.
  - So the two places that read the current error (the training's validation check, the run script's `td3_trial`) now read it from the inner simulator, `benv.state`. That also keeps full precision, since the history is stored as float32, like RL Zoo's.
  - The network doesn't care about the order.
- **The pushes are included** because the push is the cause and the spin change is the effect (7.3). Retagne et al. stack actions too. They used RLlib, though, and don't say how they fill the history at the start.
- **It doesn't touch the physics:** it only passes actions through and stacks what comes back (check 4 in 8.11).
- **Pitfall (unchanged):** set the satellite on the inner `BreakageEnv` (`benv.I_damaged = ...`), not on the wrapper.

### 8.6 Training: `inertia_breakage/scripts/train_td3_damage.py` (written 2026-12-25)

A copy of `rl/train_notebook_td3.ipynb`, cells 1–9, turned into a script, so it can run in the background for 3 hours and write a log. "Cell 3, line 18" means line 18 of the notebook's code cell 3.

| Notebook cell, line(s) | Now | Change to |
|---|---|---|
| 0 (markdown) | title | A docstring: what it does, the input (the damage bank), the outputs, how to run it, about 3 h |
| 1, lines 1–14 | imports | Same, plus `sys`, `time`, `datetime`, `Path` |
| 1, line 15 | `from common.envs.ADCS_gym_cont import AttitudeControlEnv` | `from breakage_env import BreakageEnv` and `from history_wrapper import HistoryWrapper` (both sit next to the script) |
| 1, lines 17–20 | IPython and tensorboard notebook commands | Drop (notebook-only) |
| 2 | device, number of cores | Unchanged |
| 3, lines 1–2 | `logpath`, `runname` | `OUT = ROOT / "inertia_breakage/results" / f"<time stamp>_train_td3_damage"`, with the usual `Tee` into `OUT / "log.txt"`; `logpath = str(OUT) + "/"`, `runname = "tensorboard"` |
| 3, line 7 | `random_seed = 0` (set, but **never used** in the original) | Keep it and use it: `np.random.seed(random_seed)` (exploration noise and replay sampling) and `torch.manual_seed(random_seed)` (network start). The slews come from the bank |
| 3, line 16 | `max_episodes = 10000` | Unchanged (D16). New: an optional number on the command line overrides it, only for the smoke test (`... train_td3_damage.py 20`) |
| new, after 3, line 16 | — | `K = 5` (D12) and `BANK = np.load(ROOT / "inertia_breakage/data/damage_bank.npz")` |
| 3, line 18 | `env = AttitudeControlEnv(torque_scale=0.5, steps=max_steps)` | `benv = BreakageEnv(np.diag([0.872, 0.115, 0.797]), steps=max_steps)` and `env = HistoryWrapper(benv, K)` |
| 3, line 20 | `state_dim = env.observation_space.shape[0]` | Unchanged: it now gives 14 × 5 = 70 |
| 4 | import the TD3 classes | Unchanged |
| new, after 4 | — | `VAL = [(BANK["val_tensors"][i], BANK["val_starts"][i]) for i in BANK["val10_index"]]` |
| 5, line 5 | `for _ in range(num_tests):` | `for I_val, q_val in VAL:` (the 10 fixed validation slews, the same at every check) |
| 5, line 8 | `obs = env.reset()` | `benv.I_damaged = I_val` then `obs = env.reset(q_val)` |
| 5, line 17 | `obs_list.append(obs)` | `obs_list.append(np.array(benv.state))`: the current observation, since the memory's first numbers are the oldest step (8.5) |
| 6 | `policy = TD3(lr, state_dim, ...)`, buffer, writer | Unchanged: TD3 builds the wider first layer from `state_dim` |
| 7, line 13 | `state = env.reset()` | The episode block below |
| 7, line 48 | `print(...)` | Also print the episode number and elapsed time, so `log.txt` is the validation curve |
| 7, lines 53–55 | `torch.save(...)` of `best_*.dat` in the working folder | Save into `OUT` (kept for the record; the final model is the one used, D19) |
| 8–9 | Save the final actor and critics in the working folder | Save into `OUT` as `final_actor.dat`, `final_critic1.dat`, `final_critic2.dat` |
| 10–16 | Test run and plots | Not copied (the Phase 2 run script does the testing) |

- **Why the slews come from the bank:** the simulator draws its own random slew inside numba-compiled code, whose random numbers can't be seeded from Python, so the original training wasn't repeatable. The bank draws each slew with a seeded generator (the same distribution: axis uniform over the sphere, 30°–150°), and training passes it in with `reset(q)`.
- **Phase 0 doesn't need this:** it is retrained exactly as before (Section 6.3).

The episode block (replaces cell 7, line 13):

```python
    benv.I_damaged = BANK["train_tensors"][episode - 1]    # --- episode n flies damaged satellite n from the bank
    state = env.reset(BANK["train_starts"][episode - 1])   # --- on its own random 30-150 deg slew, from rest
```

- **Everything else in the loop is unchanged:** exploration noise, `replay_buffer.add`, `policy.update`, and the reward.
- **No test case is ever used** here: training uses `train_tensors`, and the checks use `val_tensors`.
- **Run it** from `simulation/` as `caffeinate -i .venv/bin/python inertia_breakage/scripts/train_td3_damage.py`.
- **Memory:** the replay buffer holds longer inputs (70 numbers instead of 11), so it uses about 1 GB of memory, more than Phase 0.

### 8.7 Robust PID: `inertia_breakage/scripts/tune_pid_gains_robust.py` (written 2026-12-25)

A copy of `scripts/tune_pid_gains_5slew.py` with only these changes:

| Line(s) in the original | Now | Change to |
|---|---|---|
| 1–20 | docstring | Same, plus: tuned over 5 satellites from the damage bank; the input and outputs; about 70 min |
| new, after 30 | — | `SATS = np.load(Path(__file__).resolve().parents[1] / "data/damage_bank.npz")["pid_tensors"]` (the 5 tuning satellites, D20) |
| 33–43 | `score()`: 5 slews, `cost_s / 5` | 5 satellites × 5 slews (below) |
| 62 | `parents[1]` | `parents[2]` |
| 63 | `results/..._tune_pid_gains_5slew` | `inertia_breakage/results/<time stamp>_tune_pid_gains_robust` |
| 74–75 | limits; `ps.eq_gains()` | Unchanged. The grid is still built around the undamaged inertia, because `ps.i_sc` is never touched: only `ps.env` is replaced |
| 79–93 | the 3 stages | Unchanged (D21: the same 3 knobs) |
| 98 | `np.save(OUT / "pid_gains.npy", ...)` | `pid_gains_robust.npy` |
| 99–101 | the result on each tuning slew | The result on each of the 25 (satellite, slew) runs |
| new, at the end | — | Score the robust gains **and** the Phase 0 gains on 50 validation satellites × the 5 slews (average cost, worst settling time, worst overshoot). This shows what the robustness bought, and whether 5 tuning satellites were enough |

The new `score()`:

```python
def score(gains):
    # --- one gain set on 5 satellites x 5 slews: average cost, worst settling time, worst overshoot
    import pid.pid_sim as ps # --- imported here so every worker process gets its own simulator
    from breakage_env import BreakageEnv
    k1, k2, ki = gains
    ts, os_, cost = 0, 0, 0
    for I_sat in SATS:
        ps.env = BreakageEnv(I_sat) # --- fly this satellite (replace env; never change ps.env.I in place)
        for slew in SLEWS:
            _, _, _, _, _, ts_s, os_s, cost_s = ps.run_sim(k1, k2, ki, slew)
            ts = max(ts, ts_s)
            os_ = max(os_, os_s)
            cost = cost + cost_s / (5 * len(SATS))
    return ts, os_, cost
```

- **As written:** `score(gains, sats=None)` takes the satellites as an option, so the validation comparison reuses it (`score_val`, on the first 50 validation satellites). `... tune_pid_gains_robust.py check` is the check run (undamaged only), saved as `..._tune_pid_gains_robust_check`. The validation comparison reads the newest Phase 0 gains, so **run the Phase 0 re-tune first**.
- **If no gain set meets the limits on all 25 runs** in the fine or finest stage, the script already keeps the previous winner and says so (lines 89–91). If that happens, decide whether the limits should apply to every satellite or only to the undamaged one.
- **Run it** as `.venv/bin/python inertia_breakage/scripts/tune_pid_gains_robust.py`: 2,024 gain sets × 25 runs = 50,600 runs, about 70 min on 8 cores (5× the runs of the Phase 0 tuning, which took 14 min).

### 8.8 Copy the Chosen Models into `models/`

| Copy to | From |
|---|---|
| `models/td3_prepared_actor.dat` | `final_actor.dat` (D19) in `results/<time stamp>_train_td3_damage/` |
| `models/td3_prepared_critic1.dat`, `..._critic2.dat` | The matching final critics (kept for the record) |
| `models/pid_gains_robust.npy` | `results/<time stamp>_tune_pid_gains_robust/pid_gains_robust.npy` |

Record each file's SHA-256 here when it's made, so later changes can't silently swap them.

### 8.9 Phase 2 Run Script: `inertia_breakage/scripts/compare_phase2_by_angle.py` (written 2026-12-25)

A copy of `scripts/compare_pid_td3_by_angle.py` with only these changes:

| Line(s) in the original | Now | Change to |
|---|---|---|
| 1–21 | docstring | Phase 2: which satellite (0 = undamaged, 1–6 = the cases), the inputs and outputs |
| 23 | imports | Add `import json` |
| 32 | `from common.envs.ADCS_gym_cont import AttitudeControlEnv` | `from breakage_env import BreakageEnv` and `from history_wrapper import HistoryWrapper` |
| 36 | `ROOT = Path(__file__).resolve().parents[1]` | `parents[2]` (one folder deeper) |
| 37 | `MODEL = ROOT / "rl/trained_models/td3_10000ep/..."` | `MODEL = ROOT / "inertia_breakage/models/td3_prepared_actor.dat"` |
| 38 | `GAINS = sorted(ROOT.glob(...))[-1]` | `GAINS = ROOT / "inertia_breakage/models/pid_gains_robust.npy"` |
| new, after 40 | — | `N = int(sys.argv[1])`; `if N == 0:` `I_CASE = np.diag([0.872, 0.115, 0.797])` and `KEY = "undamaged"`; `else:` `CASE = json.load(open(ROOT / "inertia_breakage/planning/cases.json"))["cases"][N - 1]`, `I_CASE = np.array(CASE["inertia_tensor"])` and `KEY = CASE["key"]` |
| 43 | `OUT = ROOT / "results" / f"..._compare_pid_td3_by_angle"` | `OUT = ROOT / "inertia_breakage/results" / f"..._compare_phase2_case{N}_{KEY}"` |
| 55–56 | `policy = TD3(3e-4, 11, 3, 1.0)`, then load | `state = torch.load(MODEL, map_location=device)`; `K = state["l1.weight"].shape[1] // 14` (the first layer has 14 × K inputs); `policy = TD3(3e-4, 14 * K, 3, 1.0)`; `policy.actor.load_state_dict(state)` |
| 57 | `tenv = AttitudeControlEnv(torque_scale=0.5, steps=500)` | `tenv = HistoryWrapper(BreakageEnv(I_CASE), K)` |
| new, after 57 | — | `ps.env = BreakageEnv(I_CASE)` (the PID's simulator: the same satellite) |
| 123–124 | `np.savez(...)` | Also save `N`, `inertia_tensor` and `K` |

- **No change to `pid_trial` or `metrics`.** `td3_trial` reads the current error, `omega`, `torque_scale` and `max_ang_velo` from TD3's inner simulator `tbenv`, because with RL Zoo's wrapper the memory's first numbers are the oldest step (8.5).
- **Everything else stays identical:** the 100 axes from seed 0, the 9 angles, the shared metric code. So every number lines up one-to-one with Phase 0.
- **The saved names stay `PID_...` and `TD3_...`**, so the tables code reads Phase 2 results with few changes (8.10).
- **Reading K from the actor file** means the run script and the training run can never disagree about the memory length.
- **Run it** as `.venv/bin/python inertia_breakage/scripts/compare_phase2_by_angle.py 0` up to `6`: about 7 min each, about 50 min for all 7.

### 8.10 Tables

- **Phase 2 tables per satellite:** `make_tables_phase2.py`, a copy of `scripts/make_tables_by_angle.py`:
  - line 24: `parents[2]`;
  - line 25: `DATA` = the newest `inertia_breakage/results/*_compare_phase2_case<N>_*/compare_by_angle.npz`, with N from the command line;
  - lines 28 and 36: output to `inertia_breakage/results/<time stamp>_tables_phase2_case<N>/tables_case<N>.md`;
  - a line at the top of the output: "PID = robust PID, TD3 = prepared TD3";
  - new, at the end: a "change from the undamaged satellite" block, reading the Phase 2 run on satellite 0. It gives each metric's median for both controllers, undamaged and damaged, plus slew-by-slew counts (e.g. in how many slews each controller got slower).
- **The Phase 0 / Phase 2 summary:** `make_summary_phase0_phase2.py` (new).
  - **Undamaged satellite:** one table with all four controllers (Phase 0 PID, Phase 0 TD3, robust PID, prepared TD3). Columns: success, spin-outs, median final error, median settling time, median overshoot, median RMS torque.
  - **Each of the 6 cases:** the robust PID and prepared TD3, the same columns, each with its change from that controller's undamaged run. Plus slew-by-slew counts for prepared TD3 vs robust PID on the same 900 slews.
  - It reads the newest Phase 0 comparison (top-level `results/*_compare_pid_td3_by_angle/`) and the Phase 2 runs (0–6).
- **The validation curve** (validation reward vs episode) is in the training run's `log.txt`, for a figure later.

### 8.11 Checks Before Trusting Any Phase 2 Result

1. **The split changed nothing** (passed 2026-12-25, on a scratch copy; the diagrams were byte-identical too): re-running `lm50_damage_cases.py` after the split gives a byte-identical `cases.json` (SHA-256 now: `31da08adfee84d79a900d523aafcc3360c8d4e51b8ba9fcb45183115a2207906`).
2. **Same physics** (passed 2026-12-25: identical to the last digit on the 5 tuning slews): `BreakageEnv` with the undamaged tensor reproduces the Phase 0 PID runs (matching to rounding). This shows the full-tensor equation is the same simulator.
3. **The bank:**
   - It is repeatable: the same seed gives the same file.
   - Every tensor is symmetric and positive definite, and physically possible (each principal moment at most the sum of the other two).
   - Every satellite keeps at least 50% of the array.
   - The coverage printout matches the trial in 8.4.
4. **The wrapper** (passed 2026-12-25, in RL Zoo's layout: the newest 11 observation numbers equal the simulator's own, the rest are zeros after a reset, the last 5 pushes are stored oldest first, and a slew flown through the wrapper follows exactly the same path as one without it):
   - Its newest 11 observation numbers (numbers 45–55 of 70) equal the simulator's own observation.
   - After a reset, the older observation slots and all pushes are zero (RL Zoo's rule).
   - A slew flown through the wrapper, with the same pushes, follows exactly the same path as one flown without it.
5. **Repeatable training** (passed 2026-12-25, on a scratch copy: identical validation numbers and byte-identical final actors; about 0.47 s per training episode including the checks, so about 2.6–2.8 h for 10,000 on this laptop): two 20-episode smoke runs with the same seed print the same numbers. This also gives the time per episode.
6. **The robust-tuning copy is faithful** (first part passed 2026-12-25: `score()` on the undamaged satellite equals the Phase 0 `score()` exactly; the full check run waits for the Phase 0 re-tune): with `SATS` set to the undamaged satellite only, the script returns exactly the new Phase 0 gains (the same SHA-256 as Phase 0's `pid_gains.npy` after the redo).
7. **The run script is faithful** (passed 2026-12-25 on a scratch copy, 2 angles × 4 axes: the PID columns are identical to the Phase 0 script's; repeat it on the full 900 slews after the Phase 0 redo): run on satellite 0 with the Phase 0 PID gains, its PID columns match the Phase 0 comparison (to rounding, as in check 2).
8. **Copies:** the SHA-256 of every file in `models/` is recorded (8.8).
9. **No peeking:** the 6 test cases appear only in the Phase 2 run step. They are never used in training, validation, model choice or tuning.

### 8.12 Run Times

| Step | Time |
|---|---|
| **Phase 0 redo** | |
| Re-tune the PID | About 14 min on 8 cores |
| Retrain TD3 | About 2 h 45 min |
| Comparison and tables | About 7 min |
| **Phase 2** | |
| Split the model; re-run the cases | Seconds |
| Damage bank | About 5 s |
| Training smoke tests (2 × 20 episodes) | About 2 min |
| TD3 training, 10,000 episodes | About 3 h |
| Robust PID: check run (undamaged only) | About 14 min |
| Robust PID: real run (5 satellites) | About 70 min on 8 cores |
| Phase 2 runs, 7 satellites × 1,800 episodes | About 50 min |
| Tables and summary | Seconds |
| **Total** | **About 8.5 h of computer time** (3 h for Phase 0, 5.5 h for Phase 2), mostly unattended |

On one computer, run the TD3 trainings and the PID tunings one after the other, not at the same time: each uses most of the CPU.

**Decided (2026-12-25):** both TD3 trainings run on your M4 laptop, and both PID tunings on this laptop, so training and tuning can run at the same time. The TD3 times above are from this laptop; the M4's will differ. Match the M4's packages to `requirements-lock.txt` (in `simulation/`) first.

---

## 9. Outline Sections Updated (2026-12-25)

Approved and edited on 2026-12-25 (your quoted notes left word for word):
- **Top and Section 1 (Introduction, lines 5–6, 19, 31, 33, 59–61):** the two phases become Phase 0 (no breakage) and Phase 2 (prepared on the ground). The ½ fix is decided and planned now, no longer "later".
- **1.4:** the suggested research question and the Phase 2 hypothesis say "retraining on varied inertia". The Phase 1 hypothesis and its "Decide" bullets go. The Phase 2 hypothesis needs rewording, since Phase 2 compares the two prepared controllers. The "Decide: whether the PID also gets re-tuned" bullet is decided: robust tuning.
- **2.5–2.6:** domain randomization and memory-based meta-RL (Peng et al. 2018; Duan et al. 2016; Beck et al. 2023; Retagne et al.). The gap: preparing both controllers on the ground for damage, compared fairly.
- **3.1 / 3.2.2:** the two simulator fixes (the ½, and the quaternion rate, eq. 11).
- **3.4 (line 392):** "k1 and ki act twice as strongly" becomes outdated after the ½ fix.
- **3.5 (lines 464, 474):** "TD3 as Trained (Phase 1)" becomes Phase 0; "the quaternion rate (always 0 in this simulator)" is now filled in.
- **3.6 (3.6.1–3.6.4):** "varied inertia" becomes the damage bank. 3.6.1: a random damaged satellite each episode, damaged from the start. 3.6.2: stacked observations, k = 5. 3.6.3: robust PID included. 3.6.4: the budget and checks.
- **3.8 (lines 598–599):** Phase 0 and Phase 2 on the same trials.
- **4 (lines 609, 622):** the charts compare Phase 0 and Phase 2 controllers, per test case instead of against a smooth inertia sweep.
- **4.6:** the prepared controllers on the undamaged satellite vs Phase 0.
- **5.x, 5.5 (lines 674–698):** retraining vs re-tuning; Limitations: one training seed; the test damage types are inside the training family; robust rather than adaptive PID; the same 3 PID knobs; no impact push; no unprepared controllers on the damaged cases.
- **Future work (lines 816, 844):** the stacked-observations item is now done; an adaptive PID can be added.

---

## 10. Files and Sources

- `lm50_damage_cases.py`: builds the model, defines and computes the cases, draws the diagrams. Run from `simulation/`: `.venv/bin/python inertia_breakage/planning/lm50_damage_cases.py` (a few seconds). It overwrites `cases.json` and `diagrams/`.
- `cases.json`: the model (sizes, masses, sources, assumptions) and, for each case: what happens, the damage shape, mass and array lost, center-of-mass shift, the full inertia tensor, the fraction left on each axis, principal moments, principal-axis tilt and the largest off-diagonal term.
- `diagrams/`: `case_0_undamaged.png`, `case_1_...` to `case_6_...`, `all_cases_overview.png`.
- Phase 2's files are listed in 8.1. Only `lm50_model.py`, `make_damage_bank.py` and `data/` exist so far (2026-12-25).

**Sources:**
- Elkins, Sood and Rumpf, "Autonomous Spacecraft Attitude Control Using Deep Reinforcement Learning," IAC-20-C1.9.8 (2020), Fig. 3, eqs. 6, 9 and 11 (NASA NTRS 20205008891).
- Elkins' `detumble_gif.gif` (Blender render, in this repo).
- Lockheed Martin LM 50 product information (12U LINUSS: about 8 × 8 × 12 in; 20–60 kg).
- Retagne, Dauer and Waxenegger-Wilfing (2024), "Adaptive satellite attitude control for varying masses using deep reinforcement learning," Front. Robot. AI 11:1402846: stacked past observations and actions (Section 2.5); "five observations" (Section 4); mass 10–1,000 kg per episode (Section 3.3).
- Phase 2 background, to check before citing: Peng et al. 2018 (dynamics randomization); Duan et al. 2016 (RL²); Beck et al. 2023 (meta-RL survey).
