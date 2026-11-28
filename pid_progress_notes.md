# PID Attitude Control: Progress Notes

*Last updated 2026-11-28 · covers `first.ipynb`*

## 1. Setup

A one-axis spacecraft starts **10° off target**. A reaction wheel driven by a PID controller turns it back to 0°. A grid search tunes the gains.

| Parameter | Value |
|---|---|
| Spacecraft inertia `i_sc` | 0.00167 kg·m² (10 cm, 1 kg) |
| Wheel inertia `i_rw` | 9×10⁻⁶ kg·m² (15 mm, 0.08 kg) |
| Max torque / wheel speed | 0.01 N·m / 80,000 rpm |
| Requirements | settling time ≤ 5 s, overshoot ≤ 2° |
| Time step | `dt = 0.001` s, 10 s simulated |

## 2. How the code works

- **States:** angle θ, angular velocity ω, and **z = ∫θ dt** (area under the angle curve, used by the I term).
- **Dynamics:** `dz/dt = θ`, `dθ/dt = ω`, `dω/dt = τ / I_sc`, stepped forward with **RK4**.
- **Control law (eq 7):** `τ = −k1·θ − k2·ω − ki·z`
  - **k1 (P):** pushes back in proportion to the error.
  - **k2 (D):** brakes the rotation.
  - **ki (I):** pushes against accumulated error; removes the leftover error caused by constant disturbances.
- **Hardware limits:**
  - `np.clip` limits the torque to ±0.01 N·m.
  - If the wheel is at max speed, the applied `torque` = 0.
  - The physics uses `torque` (what the wheel actually delivers), not `torque_cmd` (what the controller asks for).
- **Measures:**
  - settling time (|θ| stays within 2% = 0.2°)
  - overshoot (how far below 0°)
  - RMS torque
  - violations (seconds the wheel spent at its speed limit)
- **Cost:** `ts + os + rms_torque + violations·dt`. Lower is better.

**Starting gains (eq 15–18).** With ζ = 0.7 and `ts ≈ 4/(ζωn)`: ωn = 1.143 rad/s, and a third pole p = 5ζωn = 4.0. Matching the closed-loop equation `I·s³ + k2·s² + k1·s + ki = 0` to `(s² + 2ζωn·s + ωn²)(s + p)` gives:

```
k1 = I(ωn² + 2ζωn·p)    k2 = I(2ζωn + p)    ki = I·ωn²·p
```

**Grid search:**
1. **Coarse:** 512 combinations, each gain spaced on a log scale from 1/10× to 10× its eq 16–18 value.
2. **Fine:** 512 combinations, 0.6× to 1.8× around the coarse winner. Only gains that meet both requirements can win.

Takes about **80 s** to run.

## 3. Bugs fixed

| Error | Cause → fix |
|---|---|
| `UnboundLocalError: 'torque'` | Only set inside an `if` → set `torque = torque_cmd` before it. Also pass `torque` (not `torque_cmd`) to `rk4_step`. |
| `len[t]` TypeError | Functions use `()` → `len(t)` |
| Too many values to unpack | `run_sim` returns 7 values, not 6 → add a `_` |
| Format-string TypeError | 3 gains, 2 `%` slots → add a slot; use `%.4g` so small gains don't print as 0.00 |
| Very slow | `dt = 0.0002` meant 51M steps → `dt = 0.001` (5× faster) |

**Lesson:** test `run_sim` once by itself before starting a long search.

## 4. Things to remember

- **`dt`:** steps = 10 / dt. It must be small compared to how fast the system responds (seconds here). Check by comparing plots made with `dt = 0.001` and `dt = 0.0002`.
- **"Violation":** `np.clip` overwrites the command, so only wheel-*speed* limit hits are counted, not torque-limit hits. The wheel peaks at only about 370–1300 rpm, so **violations = 0 right now**. Pick a definition and state it in the paper.
- **`__name__ == "__main__"`** is set automatically. No rename needed.

## 5. Results (no disturbances)

| | k1 | k2 | ki | Settling time | Overshoot | Cost |
|---|---|---|---|---|---|---|
| Baseline (eq 15–18) | 0.01287 | 0.009352 | 0.008725 | 4.49 s ✅ | **2.86° ❌** | 7.35 |
| Optimized | 0.2096 | 0.03226 | 0.0005235 | 0.43 s ✅ | 0.05° ✅ | 0.48 |

**Main finding:** the textbook design breaks the overshoot limit. The second-order formula predicts about 0.46°, but the integral term adds more. The grid search fixes it.

## 6. Disturbances (next major step)

- **What they are:** small, steady pushes from solar pressure, drag and gravity gradient.
- **Why ki matters:**
  - With only P, the angle settles at a permanent offset where `k1·error = disturbance`.
  - The I term keeps growing until it cancels the disturbance completely, bringing the error to exactly 0.
- **Why the current gains aren't final:**
  - The current sim has no disturbance, so the I term only causes overshoot. The optimizer drove ki to about 0.
  - ki landed at the *lowest* edge of the search range and k1 at the *highest*, so the true best values are probably outside the range.
- **Plan:**
  1. Add `omega_dot = (torque + disturbance) / i_sc`, using a constant bias plus a step partway through.
  2. Add an error-after-disturbance term to the cost.
  3. Optionally, test several disturbance sizes.
  4. Re-tune and check that no gain is at the edge of its range.
- **Needed:** the disturbance size, source and shape from the project.

## 7. To-do

- [ ] `dt` convergence check for the paper
- [ ] Define "violation" (speed limit vs torque limit)
- [ ] Root-locus plots
- [ ] Add disturbances and re-tune (§6)
- [ ] Optional: compute baseline gains in code instead of hard-coding

## 8. Final plots

![Baseline vs optimized response](pid_results.png)

1. **Angle:**
   - Optimized reaches 0° in under 0.5 s with almost no overshoot.
   - Baseline goes past 0° to −2.9°, then slowly recovers.
2. **Angular velocity:** the slope of plot 1.
   - Optimized peaks at about −42 °/s, then brakes hard.
   - Baseline peaks at about −12 °/s, and briefly goes positive while it recovers from the overshoot.
3. **Torque:**
   - Optimized starts **clipped at −0.01 N·m** for about 0.1 s, then goes positive to brake.
   - Baseline uses far less torque, which is why it is slower.
4. **Integral z:** the area under the angle curve. It grows while θ > 0 and shrinks while θ < 0.
   - *Baseline:* z peaks when θ crosses 0° (t ≈ 1 s). It is still large at that moment, so `−ki·z` keeps pushing past target. **That is the source of the overshoot.**
   - *Optimized:* z rises to about 0.034 and stays flat. With ki ≈ 0.0005, its push (≈ 0.00002 N·m) is negligible, so **the optimizer effectively turned the I term off.**
