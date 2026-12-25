"""Turn the by-angle comparison results into markdown tables (so no number is typed by hand).

What it does
- Reads the newest results/*_compare_pid_td3_by_angle/compare_by_angle.npz.
- Prints markdown tables, one row per slew angle plus a pooled "All" row:
    main table (each cell PID / TD3), final error, overshoot, settling time, RMS torque, consistency.
- Then prints some extra facts: where TD3 spun out, each metric's median per angle, and paired
  slew-by-slew counts (e.g. in how many slews TD3 settled faster than the PID).
- Rules: spin-outs are left out of the final-error, overshoot and torque statistics (they are
  counted under consistency); settling-time statistics use only the slews that settled.

Input:  the newest results/*_compare_pid_td3_by_angle/compare_by_angle.npz (run compare_pid_td3_by_angle.py first)
Output: results/<time stamp>_make_tables_by_angle/tables_by_angle.md (everything it prints)

Run from the simulation/ folder:  .venv/bin/python scripts/make_tables_by_angle.py   (a few seconds)
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# --- where things are
ROOT = Path(__file__).resolve().parents[1] # --- the simulation/ folder (this file is in simulation/scripts/)
DATA = sorted(ROOT.glob("results/*_compare_pid_td3_by_angle/compare_by_angle.npz"))[-1] # --- newest by-angle run

# --- this run's own results folder, time-stamped
OUT = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_make_tables_by_angle"
OUT.mkdir(parents=True)

# --- save everything this script prints into its results folder too (not just the terminal)
class Tee:
    def __init__(self, path): self.file, self.term = open(path, "w"), sys.stdout
    def write(self, text): self.term.write(text); self.file.write(text)
    def flush(self): self.term.flush(); self.file.flush()
sys.stdout = Tee(OUT / "tables_by_angle.md")

print(f"*Tables from `{DATA.parent.name}`*\n")
d = np.load(DATA)
angles = list(d["angles"])
C = ("PID", "TD3")
g = {c: {k: d[f"{c}_{k}"] for k in ("final", "ts", "os", "rms", "spun", "ok")} for c in C}


def rows():
    """(label, index) for each angle row, then the pooled row."""
    for i, a in enumerate(angles):
        yield f"{a}°", np.s_[i]
    yield "**All**", np.s_[:]


def kept(c, k, idx):
    """values of metric k on trials that did not spin out"""
    v, s = g[c][k][idx].ravel(), g[c]["spun"][idx].ravel().astype(bool)
    return v[~s]


def settled(c, idx):
    """settling times of the trials that settled"""
    v = g[c]["ts"][idx].ravel()
    return v[np.isfinite(v)]


def med_ts(c, idx):
    # --- median settling time; "(98/100)" means only 98 of the 100 settled
    v, n = settled(c, idx), g[c]["ts"][idx].size
    return "never" if not len(v) else f"{np.median(v):.1f}" + ("" if len(v) == n else f" ({len(v)}/{n})")


def pct(c, idx):
    # --- success rate: ended within 0.25 deg with no spin-out
    ok = g[c]["ok"][idx].ravel()
    return f"{100 * ok.mean():.0f}%"


print("## main")
print("| Slew | Final error, median (°) | Overshoot, median (°) | Settling time to 0.25°, median (s) | RMS torque, median (N·m) | Success rate |")
print("|---|---|---|---|---|---|")
for lab, i in rows():
    print(f"| {lab} | {np.median(kept('PID','final',i)):.3f} / {np.median(kept('TD3','final',i)):.3f} "
          f"| {np.median(kept('PID','os',i)):.3f} / {np.median(kept('TD3','os',i)):.3f} "
          f"| {med_ts('PID',i)} / {med_ts('TD3',i)} "
          f"| {np.median(kept('PID','rms',i)):.3f} / {np.median(kept('TD3','rms',i)):.3f} "
          f"| {pct('PID',i)} / {pct('TD3',i)} |")

print("\n## final error (no spin-outs)")
print("| Slew | PID median | PID max | TD3 median | TD3 max |")
print("|---|---|---|---|---|")
for lab, i in rows():
    p, t = kept("PID", "final", i), kept("TD3", "final", i)
    print(f"| {lab} | {np.median(p):.3f} | {p.max():.3f} | {np.median(t):.3f} | {t.max():.3f} |")

print("\n## overshoot (no spin-outs)")
print("| Slew | PID median | PID max | TD3 median | TD3 max |")
print("|---|---|---|---|---|")
for lab, i in rows():
    p, t = kept("PID", "os", i), kept("TD3", "os", i)
    print(f"| {lab} | {np.median(p):.3f} | {p.max():.3f} | {np.median(t):.3f} | {t.max():.3f} |")

print("\n## settling time (settled trials)")
print("| Slew | PID settled | PID median | PID range | TD3 settled | TD3 median | TD3 range |")
print("|---|---|---|---|---|---|---|")
for lab, i in rows():
    p, t = settled("PID", i), settled("TD3", i)
    n = g["PID"]["ts"][i].size
    print(f"| {lab} | {len(p)}/{n} | {np.median(p):.1f} | {p.min():.1f}–{p.max():.1f} "
          f"| {len(t)}/{n} | {np.median(t):.1f} | {t.min():.1f}–{t.max():.1f} |")

print("\n## rms torque (no spin-outs)")
print("| Slew | PID median | PID range | TD3 median | TD3 range |")
print("|---|---|---|---|---|")
for lab, i in rows():
    p, t = kept("PID", "rms", i), kept("TD3", "rms", i)
    print(f"| {lab} | {np.median(p):.3f} | {p.min():.3f}–{p.max():.3f} | {np.median(t):.3f} | {t.min():.3f}–{t.max():.3f} |")

print("\n## consistency")
print("| Slew | PID success | PID spin-outs | PID SD final (°) | PID SD settling (s) | TD3 success | TD3 spin-outs | TD3 SD final (°) | TD3 SD settling (s) |")
print("|---|---|---|---|---|---|---|---|---|")
for lab, i in rows():
    out = [lab]
    for c in C:
        n = g[c]["ok"][i].size
        out += [f"{int(g[c]['ok'][i].sum())}/{n}", f"{int(g[c]['spun'][i].sum())}",
                f"{kept(c, 'final', i).std():.3f}", f"{settled(c, i).std():.1f}"]
    print("| " + " | ".join(out) + " |")

# extra facts for the write-up
print("\n## extras")
for c in C:
    s = g[c]["spun"].astype(bool)
    if s.any():
        a_i, x_i = np.nonzero(s)
        print(c, "spin-outs at (angle, axis):", [(angles[a], np.round(d["axes"][x], 2).tolist()) for a, x in zip(a_i, x_i)])
    nf = (~g[c]["ok"].astype(bool)) & (~s)
    if nf.any():
        a_i, x_i = np.nonzero(nf)
        print(c, "ended outside 0.25 deg without spin-out:", [(angles[a], round(float(g[c]['final'][a, x]), 3)) for a, x in zip(a_i, x_i)])
    for k in ("final", "ts", "os", "rms"):
        v = np.array([np.median(kept(c, k, np.s_[i])) if k != "ts" else (np.median(settled(c, np.s_[i])) if len(settled(c, np.s_[i])) else np.nan) for i in range(len(angles))])
        print(f"  {c} {k} median per angle: {np.round(v, 3).tolist()}")
# --- paired counts: the same slew, PID vs TD3
both = (g["PID"]["ts"] < np.inf) & (g["TD3"]["ts"] < np.inf)
print("paired: TD3 settles faster than PID in", int((g["TD3"]["ts"][both] < g["PID"]["ts"][both]).sum()), "of", int(both.sum()), "trials both settled")
bothk = ~(g["PID"]["spun"].astype(bool) | g["TD3"]["spun"].astype(bool))
print("paired: TD3 final error lower in", int((g["TD3"]["final"][bothk] < g["PID"]["final"][bothk]).sum()), "of", int(bothk.sum()))
print("paired: TD3 RMS torque higher in", int((g["TD3"]["rms"][bothk] > g["PID"]["rms"][bothk]).sum()), "of", int(bothk.sum()))
print("paired: TD3 overshoot lower in", int((g["TD3"]["os"][bothk] < g["PID"]["os"][bothk]).sum()), "of", int(bothk.sum()))
