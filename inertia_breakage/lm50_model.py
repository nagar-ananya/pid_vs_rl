"""The LM 50 satellite model and the damage function, shared by the 6 test cases and the damage bank.

Moved out of planning/lm50_damage_cases.py without changing a line, so both use the same code:
- the model: a box bus with two flat solar wings, sized so its inertia is exactly the simulator's [0.872, 0.115, 0.797] kg m^2
- tip_corner: the triangle shape used for corner damage
- apply_case: a satellite's new mass, center of mass and full inertia tensor after a piece of wing is lost

Importing it only builds the model (and checks it against the simulator); it writes nothing.
"""
import numpy as np

# ----------------------------------------------------------------------------------------------
# 1. The LM 50 model
# ----------------------------------------------------------------------------------------------
I_SIM = np.array([0.872, 0.115, 0.797]) # --- the simulator's inertia (x, y, z), kg m^2

# --- the "spread" of mass along each axis (S_x = sum of m*x^2, etc.); the inertia is made of these:
#     Ixx = S_y + S_z, Iyy = S_x + S_z, Izz = S_x + S_y
S_X = (I_SIM[1] + I_SIM[2] - I_SIM[0]) / 2 # --- 0.020: very little spread along x -> the satellite is thin along x
S_Y = (I_SIM[0] + I_SIM[2] - I_SIM[1]) / 2 # --- 0.777: lots of spread along y -> the long wings
S_Z = (I_SIM[0] + I_SIM[1] - I_SIM[2]) / 2 # --- 0.095

# --- shape choices, estimated by eye from Elkins' Fig. 3 / Blender render (not measured, not verified)
A = 0.20        # --- bus width = bus depth (y and x), m; about the 12U LM 50 bus width (8 in). The one free size choice
L_OVER_A = 6.0  # --- each wing is about 6 bus-widths long
W_OVER_C = 0.6  # --- each wing is about 0.6 of the bus height
T = 0.02        # --- wing thickness (x), m
N_PANELS = 3    # --- each wing drawn as 3 hinged panels (for the "outer panel" case and the drawings)

Y0 = A / 2            # --- the wings start at the bus's side faces
L = L_OVER_A * A      # --- wing length, m
# --- solve the wing mass and bus mass from S_x and S_y (both uniform: a solid box bus, flat uniform wings)
wing_sy = (Y0 + L / 2) ** 2 + L ** 2 / 12 # --- S_y of one wing per kg
M_WING = (S_Y - S_X) / (2 * (wing_sy - T ** 2 / 12)) # --- kg per wing
M_BUS = (S_X - 2 * M_WING * T ** 2 / 12) * 12 / A ** 2 # --- kg
# --- then the bus height from S_z
C = np.sqrt(12 * S_Z / (M_BUS + 2 * M_WING * W_OVER_C ** 2)) # --- bus height, m
W = W_OVER_C * C      # --- wing height, m
M_TOTAL = M_BUS + 2 * M_WING
I_MODEL = np.diag([S_Y + S_Z, S_X + S_Z, S_X + S_Y]) # --- = diag(I_SIM) by construction, about the center of mass

# --- each wing as a fine grid of small cells (5 mm), so any shape can be cut out of it
NY, NZ = int(round(L / 0.005)), int(round(W / 0.005))
DY, DZ = L / NY, W / NZ
s_c = (np.arange(NY) + 0.5) * DY # --- distance of each cell column from the wing root, m
z_c = -W / 2 + (np.arange(NZ) + 0.5) * DZ
S_GRID, Z_GRID = np.meshgrid(s_c, z_c, indexing="ij") # --- (NY, NZ)
M_CELL = M_WING / (NY * NZ)
OWN = M_CELL * np.diag([T ** 2, DY ** 2, DZ ** 2]) / 12 # --- each cell's own second moments (thickness, width, height)


def wing_cells(side):
    """Positions (N, 3) of one wing's cells; side = +1 for the +y wing, -1 for the -y wing."""
    y = side * (Y0 + S_GRID.ravel())
    return np.column_stack([np.zeros_like(y), y, Z_GRID.ravel()])


def second_moment(r, own_total):
    """Second-moment matrix S = sum m r r^T (+ the cells' own), for cells of mass M_CELL at positions r."""
    return M_CELL * r.T @ r + own_total


def inertia_from_S(S):
    return np.trace(S) * np.eye(3) - S # --- I = (sum m |r|^2) E - sum m r r^T


# --- check: the grid wings plus the solid bus give the simulator's inertia
S_bus = M_BUS * np.diag([A ** 2, A ** 2, C ** 2]) / 12
S_wings = sum(second_moment(wing_cells(s), NY * NZ * OWN) for s in (+1, -1))
assert np.allclose(inertia_from_S(S_bus + S_wings), I_MODEL, rtol=1e-9), "grid model does not match the simulator"
assert np.allclose(np.diag(I_MODEL), I_SIM)


# ----------------------------------------------------------------------------------------------
# 2. Damage shapes and the damage function
# ----------------------------------------------------------------------------------------------
def tip_corner(s, z, frac_len=0.25, frac_h=0.5):
    """Triangle at the top outer corner: frac_len of the wing length along the top edge, frac_h of its height down the tip."""
    return (L - s) / (frac_len * L) + (W / 2 - z) / (frac_h * W) <= 1


def apply_case(case):
    """New mass, center of mass and inertia tensor (about the new center of mass, bus axes) for one case."""
    side = case["side"]
    r_old = wing_cells(side) if side != 0 else None
    S0 = S_bus + S_wings # --- about the original center of mass (the origin)
    if "bend_deg" in case:
        b = np.deg2rad(case["bend_deg"])
        s = S_GRID.ravel()
        r_new = np.column_stack([s * np.sin(b), side * (Y0 + s * np.cos(b)), Z_GRID.ravel()]) # --- swung toward +x about the root hinge
        R = np.array([[np.cos(b), -side * np.sin(b), 0], [side * np.sin(b), np.cos(b), 0], [0, 0, 1]])
        own = NY * NZ * OWN
        S_new = S0 - second_moment(r_old, own) + second_moment(r_new, R @ own @ R.T)
        first = M_CELL * (r_new - r_old).sum(0) # --- sum m r (was 0)
        m_new, lost_mask = M_TOTAL, np.zeros(NY * NZ, bool)
        area_kept = 1 - (1 - np.cos(b)) / 2 # --- the bent wing still makes power, at cos(20 deg) if the arrays face the sun
    else:
        lost_mask = case["lost"](S_GRID, Z_GRID).ravel()
        S_new, first, n_lost = S0.copy(), np.zeros(3), 0
        for sd in ((+1, -1) if side == 0 else (side,)): # --- side 0 = the same damage on both wings
            r_lost = wing_cells(sd)[lost_mask]
            S_new = S_new - second_moment(r_lost, lost_mask.sum() * OWN)
            first = first - M_CELL * r_lost.sum(0)
            n_lost += lost_mask.sum()
        m_new = M_TOTAL - M_CELL * n_lost
        area_kept = 1 - n_lost / (2 * NY * NZ)
    com = first / m_new
    S_com = S_new - m_new * np.outer(com, com) # --- move to the new center of mass (parallel axis)
    I_new = inertia_from_S(S_com)
    evals, evecs = np.linalg.eigh(I_new)
    tilt = max(np.degrees(np.arccos(min(1.0, np.abs(evecs[:, i]).max()))) for i in range(3)) # --- how far the principal axes turn away from the bus axes
    off = I_new - np.diag(np.diag(I_new))
    return dict(mass_lost_pct=100 * (1 - m_new / M_TOTAL), array_kept_pct=100 * area_kept,
                com_shift_mm=(1000 * com).tolist(), inertia_tensor=I_new.tolist(), diagonal=np.diag(I_new).tolist(),
                fraction_remaining=(np.diag(I_new) / I_SIM).tolist(), principal_moments=evals.tolist(),
                principal_axis_tilt_deg=float(tilt), largest_off_diagonal=float(np.abs(off).max()),
                largest_off_diagonal_pct_of_Iyy=float(100 * np.abs(off).max() / I_new[1, 1])), lost_mask
