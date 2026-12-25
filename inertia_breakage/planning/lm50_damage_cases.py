"""Planning tool: define the 6 proposed inertia-breakage cases on a simple LM 50 model, work out each case's
new inertia, and draw each case. Nothing here runs a controller or the simulator.

What it does
1. Builds the LM 50 model: a box bus with two flat solar wings along +y and -y, the shape in Fig. 3 of
   Elkins et al. (IAC 2020) and in Elkins' Blender render (detumble_gif.gif). The paper gives no dimensions,
   so the proportions are estimated from the figure. The sizes and masses are then solved so that the
   model's inertia is exactly the simulator's [0.872, 0.115, 0.797] kg m^2.
2. For each damage case, removes (or moves) the damaged part of a wing and works out the satellite's new
   mass, center of mass, and full inertia tensor about the new center of mass, in the bus axes (the axes
   the reaction wheels and sensors are fixed to).
3. Draws each case (front view onto the wings, plus a top view), an overview of all 5, and the undamaged model.

Output (in inertia_breakage/planning/, overwritten on every run, since these are the stored case definitions)
- cases.json: the model and every case's numbers
- diagrams/case_0_undamaged.png, case_1_....png ... case_6_....png, all_cases_overview.png
- prints a summary table

Run from the simulation/ folder:  .venv/bin/python inertia_breakage/planning/lm50_damage_cases.py   (a few seconds)
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

HERE = Path(__file__).resolve().parent
(HERE / "diagrams").mkdir(exist_ok=True)

import sys
sys.path.insert(0, str(HERE.parent)) # --- lm50_model.py is one folder up, next to the experiment code
from lm50_model import * # --- the LM 50 model, tip_corner and apply_case (moved there so the damage bank uses the same code)

# ----------------------------------------------------------------------------------------------
# 1. The LM 50 model: in lm50_model.py (imported above)
# ----------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------
# 2. The damage cases
# ----------------------------------------------------------------------------------------------


CASES = [
    dict(id=1, key="tip_corner_clipped", name="Wing-tip corner clipped",
         what="A glancing hit shears the top outer corner off one wing (a triangle along the last quarter of the top edge and down half the tip).",
         side=+1, lost=lambda s, z: tip_corner(s, z),
         shape=dict(kind="triangle", wing="+y", along_top_edge=0.25, down_tip=0.5, units="fractions of wing length / height")),
    dict(id=2, key="hole_punched", name="Rectangular hole punched through a wing",
         what="Debris punches straight through one wing, knocking out a rectangle in the middle of its height, between 50% and 70% of the way out.",
         side=+1, lost=lambda s, z: (s >= 0.5 * L) & (s < 0.7 * L) & (np.abs(z) < 0.25 * W),
         shape=dict(kind="rectangle", wing="+y", from_root=[0.5, 0.7], height=[-0.25, 0.25], units="fractions of wing length / height")),
    dict(id=3, key="outer_panel_lost", name="Outer panel lost",
         what="A hit on the outermost of the wing's 3 panels breaks its hinge; the whole panel (the outer third of the wing, a full-height rectangle) floats away.",
         side=+1, lost=lambda s, z: s >= (2 / 3) * L,
         shape=dict(kind="rectangle", wing="+y", from_root=[2 / 3, 1.0], height=[-0.5, 0.5], units="fractions of wing length / height")),
    dict(id=4, key="half_wing_lost", name="Half a wing lost",
         what="One wing snaps at mid-span; its outer half is gone.",
         side=+1, lost=lambda s, z: s >= 0.5 * L,
         shape=dict(kind="rectangle", wing="+y", from_root=[0.5, 1.0], height=[-0.5, 0.5], units="fractions of wing length / height")),
    dict(id=5, key="both_tips_clipped", name="Both wing tips clipped",
         what="Fragments from one debris cloud shear the top outer corner off both wings (the same triangle as case 1, on each wing).",
         side=0, lost=lambda s, z: tip_corner(s, z), # --- side 0 = both wings
         shape=dict(kind="triangle", wing="both", along_top_edge=0.25, down_tip=0.5, units="fractions of wing length / height")),
    dict(id=6, key="whole_wing_lost", name="Whole wing lost",
         what="A large hit tears one whole wing off at its root; half of the solar array is gone.",
         side=+1, lost=lambda s, z: np.ones_like(s, dtype=bool),
         shape=dict(kind="whole wing", wing="+y")),
]
# --- (dropped 2026-12-25, the user's choice: a wing bent 20 deg at its hinge. The "bend_deg" code in apply_case (lm50_model.py) still supports it.)




results = []
for case in CASES:
    res, mask = apply_case(case)
    case["res"], case["mask"] = res, mask
    results.append(res)

# ----------------------------------------------------------------------------------------------
# 3. Store the cases
# ----------------------------------------------------------------------------------------------
model = dict(
    shape_source="Elkins et al. (IAC 2020), Fig. 3, and Elkins' Blender render (detumble_gif.gif): a box bus with two flat solar wings along +y and -y. Proportions estimated by eye; no dimensions are published.",
    inertia_source="the simulator's diagonal inertia [0.872, 0.115, 0.797] kg m^2 (Elkins et al.'s LM50 model); the model's sizes and masses are solved to match it exactly",
    assumptions=["uniform solid bus", "uniform flat wings", "rigid before and after the damage", "bus (computer, wheels, sensors, battery) never damaged",
                 "damage happens before the slew starts unless decided otherwise", "no push from the impact itself"],
    bus_m=dict(x=A, y=A, z=float(C)), wing_m=dict(length_y=float(L), height_z=float(W), thickness_x=T, panels=N_PANELS),
    mass_kg=dict(bus=float(M_BUS), each_wing=float(M_WING), total=float(M_TOTAL),
                 note="model masses only; the simulator never uses mass, only inertia. A uniform-density model is lighter than the real LM 50 (20-60 kg)"),
    axes="x: out of the wing faces (thin direction); y: along the wings; z: up the bus (wing height)",
)
out = dict(model=model, simulator_inertia=I_SIM.tolist(), cases=[])
for case in CASES:
    out["cases"].append(dict(id=case["id"], key=case["key"], name=case["name"], what_happens=case["what"], damage_shape=case["shape"], **case["res"]))
(HERE / "cases.json").write_text(json.dumps(out, indent=2))

# --- summary
print(f"LM 50 model: bus {A*100:.0f} x {A*100:.0f} x {C*100:.1f} cm (x, y, z), {M_BUS:.2f} kg; each wing {L*100:.0f} x {W*100:.1f} cm (y, z), "
      f"{M_WING:.3f} kg ({M_WING/(L*W):.2f} kg/m^2); total {M_TOTAL:.2f} kg; tip to tip {(A+2*L)*100:.0f} cm")
print(f"wings' share of the spread: S_y {100*(S_wings[1,1])/S_Y:.1f}%, S_z {100*S_wings[2,2]/S_Z:.1f}%, S_x {100*S_wings[0,0]/S_X:.1f}%\n")
print(f"{'case':44s} {'mass lost':>9s} {'array kept':>10s} {'Ixx':>14s} {'Iyy':>14s} {'Izz':>14s} {'max off-diag':>16s} {'axis tilt':>9s} {'CoM shift (mm)':>22s}")
for case in CASES:
    r = case["res"]
    d, f = r["diagonal"], r["fraction_remaining"]
    print(f"{case['id']}. {case['name']:41s} {r['mass_lost_pct']:8.1f}% {r['array_kept_pct']:9.1f}% "
          + " ".join(f"{d[i]:.3f} ({100*(f[i]-1):+5.1f}%)" for i in range(3))
          + f" {r['largest_off_diagonal']:.4f} ({r['largest_off_diagonal_pct_of_Iyy']:4.1f}% Iyy) {r['principal_axis_tilt_deg']:7.2f}° "
          + "[" + ", ".join(f"{c:+6.1f}" for c in r["com_shift_mm"]) + "]")

# ----------------------------------------------------------------------------------------------
# 4. Diagrams
# ----------------------------------------------------------------------------------------------
BUS_C, WING_C, LOST_C, EDGE_C = "#C9B98A", "#1F2A6B", "#D1352B", "#333333"
FRONT_Y, TOP_Y = (-C / 2 - 0.16, C / 2 + 0.42), (-0.5, 0.25) # --- vertical extent of the front and top views (m)
HEIGHTS = [FRONT_Y[1] - FRONT_Y[0], TOP_Y[1] - TOP_Y[0]] # --- so both views are drawn at the same scale


def draw_front(ax, case=None, debris=True, labels=True):
    """Front view: looking at the wing faces from +x (y to the right, z up)."""
    ax.add_patch(Rectangle((-A / 2, -C / 2), A, C, fc=BUS_C, ec=EDGE_C, lw=1, zorder=3))
    for side in (+1, -1):
        bent = case is not None and "bend_deg" in case and case["side"] == side
        length = L * np.cos(np.deg2rad(case["bend_deg"])) if bent else L # --- a bent wing looks shorter from the front
        y_root = side * Y0
        x0 = y_root if side > 0 else y_root - length
        ax.add_patch(Rectangle((x0, -W / 2), length, W, fc=WING_C, ec=EDGE_C, lw=1, zorder=2))
        for k in range(1, N_PANELS): # --- panel hinge lines
            yk = y_root + side * k * length / N_PANELS
            ax.plot([yk, yk], [-W / 2, W / 2], color="#8A93C9", lw=0.8, zorder=2.5)
        if bent: # --- where the wing used to be
            xo = y_root if side > 0 else y_root - L
            ax.add_patch(Rectangle((xo, -W / 2), L, W, fc="none", ec="#888888", lw=1, ls="--", zorder=1))
    for side in (((+1, -1) if case["side"] == 0 else (case["side"],)) if case is not None and "lost" in case else ()):
        shp = case["shape"]
        if shp["kind"] == "triangle":
            yt, zt = side * (Y0 + L), W / 2
            pts = [(yt, zt), (yt - side * shp["along_top_edge"] * L, zt), (yt, zt - shp["down_tip"] * W)]
            hit = (yt - side * 0.08 * L, zt - 0.12 * W)
        elif shp["kind"] == "whole wing":
            pts = [(side * Y0, -W / 2), (side * (Y0 + L), -W / 2), (side * (Y0 + L), W / 2), (side * Y0, W / 2)]
            hit = (side * (Y0 + 0.5 * L), 0)
        else:
            s0, s1 = shp["from_root"]
            z0, z1 = shp["height"]
            ya, yb = side * (Y0 + s0 * L), side * (Y0 + s1 * L)
            pts = [(ya, z0 * W), (yb, z0 * W), (yb, z1 * W), (ya, z1 * W)]
            hit = ((ya + yb) / 2, (z0 + z1) / 2 * W)
        ax.add_patch(Polygon(pts, closed=True, fc="white", ec=LOST_C, lw=1.6, ls="--", hatch="////", zorder=4))
        ax.patches[-1].set_edgecolor(LOST_C)
        ax.text(np.mean([p[0] for p in pts]), max(p[1] for p in pts) + 0.03, "lost", color=LOST_C, ha="center", va="bottom", fontsize=9, zorder=6)
        if debris:
            start = (hit[0] - side * 0.30, hit[1] + 0.30) # --- from above, on the bus side, so it stays inside the drawing
            ax.annotate("", xy=hit, xytext=start, arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.5), zorder=7)
            ax.plot(*start, "o", color="#555555", ms=6, zorder=7)
            ax.text(start[0] - side * 0.02, start[1] + 0.02, "debris", fontsize=8, color="#555555", ha="right" if side > 0 else "left", zorder=7)
    if case is not None and "bend_deg" in case:
        ax.text(case["side"] * (Y0 + 0.5 * L), W / 2 + 0.03, f"bent {case['bend_deg']:.0f}° toward +x\n(see top view)",
                ha="center", va="bottom", fontsize=8.5, color=LOST_C)
    if labels: # --- axes, Elkins' colors (x red, y green, z blue)
        o = np.array([-(Y0 + L) + 0.02, -C / 2 - 0.10])
        ax.annotate("", xy=o + [0.10, 0], xytext=o, arrowprops=dict(arrowstyle="-|>", color="#2E9E44", lw=1.3))
        ax.annotate("", xy=o + [0, 0.10], xytext=o, arrowprops=dict(arrowstyle="-|>", color="#2B6CC4", lw=1.3))
        ax.plot(*o, "o", color="#D1352B", ms=5)
        ax.text(*(o + [0.11, 0]), "y", color="#2E9E44", fontsize=9, va="center")
        ax.text(*(o + [-0.025, 0.10]), "z", color="#2B6CC4", fontsize=9, ha="center")
        ax.text(*(o + [0.0, -0.035]), "x toward you", color="#D1352B", fontsize=7.5, va="center")
    ax.set_xlim(-(Y0 + L) - 0.05, Y0 + L + 0.05)
    ax.set_ylim(FRONT_Y)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_top(ax, case=None):
    """Top view: looking down from +z (y to the right, x down)."""
    ax.add_patch(Rectangle((-A / 2, -A / 2), A, A, fc=BUS_C, ec=EDGE_C, lw=1, zorder=3))
    for side in (+1, -1):
        bent = case is not None and "bend_deg" in case and case["side"] == side
        b = np.deg2rad(case["bend_deg"]) if bent else 0.0
        root = np.array([side * Y0, 0.0])
        along = np.array([side * np.cos(b), np.sin(b)]) # --- (y, x); +x is drawn downward, so flip x when drawing
        normal = np.array([-along[1], along[0]])
        corners = [root + normal * T / 2, root + along * L + normal * T / 2, root + along * L - normal * T / 2, root - normal * T / 2]
        lost = case is not None and case.get("key") in ("outer_panel_lost", "half_wing_lost", "whole_wing_lost") and case["side"] == side
        ax.add_patch(Polygon([(c[0], -c[1]) for c in corners], closed=True, fc=WING_C, ec=EDGE_C, lw=1, zorder=2))
        if lost:
            s0 = case["shape"].get("from_root", [0, 1])[0] if case["key"] != "whole_wing_lost" else 0.0
            lc = [root + along * s0 * L + normal * T, root + along * L + normal * T, root + along * L - normal * T, root + along * s0 * L - normal * T]
            ax.add_patch(Polygon([(c[0], -c[1]) for c in lc], closed=True, fc="white", ec=LOST_C, lw=1.4, ls="--", hatch="////", zorder=4))
        if bent:
            ax.add_patch(Rectangle((side * Y0 if side > 0 else -Y0 - L, -T / 2), L, T, fc="none", ec="#888888", ls="--", lw=1, zorder=1))
            mid = root + 0.45 * L * np.array([side * np.cos(b / 2), np.sin(b / 2)]) # --- halfway between the old and the bent wing
            ax.text(mid[0], -mid[1] + 0.01, f"{case['bend_deg']:.0f}°", color=LOST_C, fontsize=9, ha="center", va="center")
    o = np.array([-(Y0 + L) + 0.02, 0.13])
    ax.annotate("", xy=o + [0.18, 0], xytext=o, arrowprops=dict(arrowstyle="-|>", color="#2E9E44", lw=1.3))
    ax.annotate("", xy=o + [0, -0.12], xytext=o, arrowprops=dict(arrowstyle="-|>", color="#D1352B", lw=1.3))
    ax.text(*(o + [0.19, 0]), "y", color="#2E9E44", fontsize=9, va="center")
    ax.text(*(o + [0.015, -0.13]), "x", color="#D1352B", fontsize=9)
    ax.text(-(Y0 + L) + 0.02, 0.2, "top view (from +z)", fontsize=8, color="#555555")
    ax.set_xlim(-(Y0 + L) - 0.05, Y0 + L + 0.05)
    ax.set_ylim(TOP_Y)
    ax.set_aspect("equal")
    ax.axis("off")


def case_text(case):
    r = case["res"]
    d, f = r["diagonal"], r["fraction_remaining"]
    com = r["com_shift_mm"]
    lines = [f"Case {case['id']}: {case['name']}", ""]
    lines += [f"{'':4s}{'before':>8s}{'after':>8s}{'change':>9s}"]
    for i, ax_name in enumerate("xyz"):
        lines.append(f"I{ax_name}{ax_name}{I_SIM[i]:8.3f}{d[i]:8.3f}{100*(f[i]-1):+8.1f}%")
    lines += ["", f"largest off-diagonal term: {r['largest_off_diagonal']:.4f}",
              f"  ({r['largest_off_diagonal_pct_of_Iyy']:.1f}% of Iyy); principal axes turn {r['principal_axis_tilt_deg']:.1f}°",
              f"center of mass moves: {np.linalg.norm(com):.0f} mm",
              f"mass lost: {r['mass_lost_pct']:.1f}% (model)",
              f"solar array kept: {r['array_kept_pct']:.0f}%",
              "bus (computer, wheels, sensors): intact"]
    return "\n".join(lines)


def case_figure(case, fname):
    fig = plt.figure(figsize=(12, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.6, 1], height_ratios=HEIGHTS, wspace=0.02, hspace=0.0)
    draw_front(fig.add_subplot(gs[0, 0]), case)
    draw_top(fig.add_subplot(gs[1, 0]), case)
    ta = fig.add_subplot(gs[:, 1]); ta.axis("off")
    ta.text(0.0, 0.98, case_text(case), family="monospace", fontsize=9, va="top")
    ta.text(0.0, 0.08, "\n".join(_wrap(case["what"], 44)), fontsize=8.5, va="top", color="#333333")
    fig.suptitle(f"Inertia breakage, Case {case['id']}: {case['name']}", fontsize=12, x=0.01, ha="left", y=0.99)
    fig.text(0.01, 0.01, "LM 50 model (shape from Elkins et al. 2020, Fig. 3; proportions estimated). Inertia in kg·m², about the new center of mass, in the bus axes.",
             fontsize=7, color="#666666")
    fig.savefig(HERE / "diagrams" / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _wrap(text, width):
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        if len(cur) + len(w_) + 1 > width:
            lines.append(cur); cur = w_
        else:
            cur = (cur + " " + w_).strip()
    return lines + [cur]


# --- undamaged model, with sizes
fig = plt.figure(figsize=(12, 4.6))
gs = fig.add_gridspec(2, 2, width_ratios=[2.6, 1], height_ratios=HEIGHTS, wspace=0.02, hspace=0.0)
af = fig.add_subplot(gs[0, 0]); draw_front(af, None)
af.annotate("", xy=(Y0 + L, W / 2 + 0.06), xytext=(Y0, W / 2 + 0.06), arrowprops=dict(arrowstyle="<->", color="#555555"))
af.text(Y0 + L / 2, W / 2 + 0.08, f"wing {L*100:.0f} cm, 3 panels", ha="center", fontsize=8.5, color="#555555")
af.annotate("", xy=(Y0 + L + 0.03, W / 2), xytext=(Y0 + L + 0.03, -W / 2), arrowprops=dict(arrowstyle="<->", color="#555555"))
af.text(Y0 + L - 0.01, -W / 2 - 0.05, f"{W*100:.1f} cm", ha="right", fontsize=8.5, color="#555555")
af.text(0, C / 2 + 0.03, f"bus {A*100:.0f}×{A*100:.0f}×{C*100:.0f} cm", ha="center", fontsize=8.5, color="#555555")
draw_top(fig.add_subplot(gs[1, 0]), None)
ta = fig.add_subplot(gs[:, 1]); ta.axis("off")
ta.text(0.0, 0.98, "\n".join([
    "Undamaged LM 50 model", "",
    "inertia (kg·m²), diagonal:",
    f"  Ixx {I_SIM[0]:.3f}  Iyy {I_SIM[1]:.3f}  Izz {I_SIM[2]:.3f}", "",
    f"bus   {M_BUS:.2f} kg (solid box)",
    f"wings {M_WING:.2f} kg each ({M_WING/(L*W):.1f} kg/m²)",
    f"tip to tip {(A + 2*L)*100:.0f} cm", "",
    "The wings hold 97% of the spread",
    "along y, so they set Ixx and Izz.",
    "Iyy (the light axis) comes mostly",
    "from the bus."]), family="monospace", fontsize=9, va="top")
fig.suptitle("LM 50 model used for the breakage cases (undamaged)", fontsize=12, x=0.01, ha="left", y=0.99)
fig.text(0.01, 0.01, "Shape from Elkins et al. (IAC 2020), Fig. 3 and their Blender render; proportions estimated by eye. Sizes and masses solved so the inertia equals the simulator's exactly.",
         fontsize=7, color="#666666")
fig.savefig(HERE / "diagrams" / "case_0_undamaged.png", dpi=150, bbox_inches="tight")
plt.close(fig)

for case in CASES:
    case_figure(case, f"case_{case['id']}_{case['key']}.png")

# --- overview: all 6 front views
fig, axs = plt.subplots(4, 2, figsize=(13, 12.5))
axs[3, 1].axis("off") # --- 7 drawings in 8 slots
draw_front(axs[0, 0], None, labels=False); axs[0, 0].set_title("Undamaged", fontsize=11, loc="left")
for ax, case in zip(axs.ravel()[1:], CASES):
    draw_front(ax, case, labels=False)
    f = case["res"]["fraction_remaining"]
    ax.set_title(f"{case['id']}. {case['name']}\nIxx {100*(f[0]-1):+.0f}%, Iyy {100*(f[1]-1):+.0f}%, Izz {100*(f[2]-1):+.0f}%",
                 fontsize=10, loc="left")
fig.suptitle("Proposed inertia-breakage cases on the LM 50 model (front view onto the wing faces; red hatching = lost)", fontsize=12, x=0.01, ha="left")
fig.savefig(HERE / "diagrams" / "all_cases_overview.png", dpi=140, bbox_inches="tight")
plt.close(fig)
print(f"\nsaved {HERE / 'cases.json'} and {len(list((HERE / 'diagrams').glob('*.png')))} diagrams in {HERE / 'diagrams'}")
