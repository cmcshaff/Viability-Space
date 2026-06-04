# 2D Survival Sampler - Two Cell System
# Connor McShaffrey
#
# DESCRIPTION: Samples survival outcomes for the two-cell model
# (Section VI.C of the paper).
# For each initial condition, the 2D dynamics are integrated until one (or
# both) agents die, then any surviving agent's 1D dynamics are integrated in
# its uncoupled viability region.
#
# Region codes:
#   1 -> T^X_α1 A^V_α2   (α1 decays in X via v^1_α1, α2 survives in V_α2)
#   2 -> A^X             (cooperative asymptotic viability)
#   3 -> T^X_α1 A^V_α2   (α1 bursts in X via v^2_α1, α2 survives in V_α2)
#   4 -> T^X_α1 T^V_α2_α2 (α1 decays in X, α2 then decays in V_α2)
#   5 -> T^X_α2 T^V_α1_α1 (α2 decays in X, α1 then decays in V_α1)
#   6 -> T^X_α2 T^V_α1_α1 (α2 decays in X, α1 then bursts in V_α1)
#   7 -> simultaneous death in X (while this is an incredibly rare outcome in the actual math and
        # a codimension 1 portion of viability space, the process of numerically integrating and 
        # and then checking to see which viability constraints have been violated produce a 
        # certain amount of error where *nearly* simultaneous deaths in X are counted as 
        # simultaneous in the numerical sweep. This condition catches said outcomes, but
        # as described in the math this is not counted as a robust survival outcome.)
#   8 -> Just a catch-all safe-guard option. It should not activate. 

    # Please note that each survival outcome is mapped to a distinct value to differentiate
    # it from other survival outcomes. The actual value it is mapped to does not actually
    # matter. Therefore, in the Mathematica notebooks these are sometimes remapped simply
    # for the sake of shading regions in a way that makes them easier to distinguish. 
    # Also, for the sake of simplifying the code, I reduced the script to only enumerate 
    # outcomes which were confirmed to exist in the model dynamics. For example, a previous
    # sweep confirmed that if α2 dies then α1 never lives, so I condensed the code to 
    # to not check for this option to when running the million simulations to recreate the data. 

#######################################################################################

import numpy as np
from scipy.integrate import solve_ivp
import os
import multiprocessing as mp
import datetime

# Parameters (Table I, Coupled Cells column) 
R_M1 = 0.064
R_M2 = 0.048
KD   = 0.05
D1   = 2
D2   = 5
K1   = 4
K2   = 1
H1   = 3   # paper h1
H2   = 4   # paper h2
F    = 10

# Viability bounds (for each cell individually) 
M_LOW  = 0.1
M_HIGH = 10

# Simulation settings 
T_FINAL = 800
SIMULTANEITY_TOL = 1e-3  # tolerance for "the other cell is also at its boundary"
OUTPUT_ROOT = r"C:\Users\user\Desktop\Viab_Decomp\PRX Life Figs\Data\Two Cell Data"

#######################################################################################
# ODEs (paper Eqns. 60-64)

def two_cell_ODE(t, vec):
    M1, M2 = vec

    # Coupling functions (Eqns. 61-62 with the "if αi present" branch)
    I_21 = (D2 * KD * M2)**H2 / (K2**H2 + (D2 * KD * M2)**H2)
    I_12 = K2**H2 / (K2**H2 + (D1 * KD * M1)**H2)

    dM1 = R_M1 * (M1**H1 / (K1**H1 + M1**H1)) * I_21 * F - KD * M1
    dM2 = R_M2 * (M2**H1 / (K1**H1 + M2**H1)) * I_12 * F - KD * M2
    return (dM1, dM2)

def cell1_alone_ODE(t, vec):
    # I_21 collapses to 1 when α2 is absent (Eqn. 61, second branch)
    M1 = vec[0]
    dM1 = R_M1 * (M1**H1 / (K1**H1 + M1**H1)) * F - KD * M1
    return (dM1,)

def cell2_alone_ODE(t, vec):
    # I_12 collapses to 1 when α1 is absent (Eqn. 62, second branch)
    M2 = vec[0]
    dM2 = R_M2 * (M2**H1 / (K1**H1 + M2**H1)) * F - KD * M2
    return (dM2,)

#######################################################################################
# Event functions for the 2D phase (four viability boundary segments)

def evt_M1_low(t, vec):  return vec[0] - M_LOW
evt_M1_low.terminal  = True
evt_M1_low.direction = -1   # α1 decays

def evt_M1_high(t, vec): return vec[0] - M_HIGH
evt_M1_high.terminal  = True
evt_M1_high.direction = 1   # α1 bursts

def evt_M2_low(t, vec):  return vec[1] - M_LOW
evt_M2_low.terminal  = True
evt_M2_low.direction = -1   # α2 decays

def evt_M2_high(t, vec): return vec[1] - M_HIGH
evt_M2_high.terminal  = True
evt_M2_high.direction = 1   # α2 bursts

EVENTS_2D = [evt_M1_low, evt_M1_high, evt_M2_low, evt_M2_high]

# Event functions for the 1D phase (single cell, upper and lower bounds)

def evt_low(t, vec):  return vec[0] - M_LOW
evt_low.terminal  = True
evt_low.direction = -1

def evt_high(t, vec): return vec[0] - M_HIGH
evt_high.terminal  = True
evt_high.direction = 1

EVENTS_1D = [evt_low, evt_high]

#######################################################################################
# Simulation primitives

def run_2D_phase(M1_0, M2_0):
    """
    Integrate the coupled dynamics until a death event or T_FINAL.
    Returns a tuple (case, boundary, survivor_state) where:
        case            : 'both_survive', 'cell1_dies', 'cell2_dies', 'simultaneous'
        boundary        : 1 (decay) or 2 (burst), or None
        survivor_state  : the OTHER cell's state at the death event, or None
    """
    sol = solve_ivp(two_cell_ODE, [0, T_FINAL], [M1_0, M2_0], events=EVENTS_2D)

    if sol.status != 1:
        return ('both_survive', None, None)

    # Find the earliest event across all four boundaries
    first_t = np.inf
    first_idx = None
    for i, te in enumerate(sol.t_events):
        if te.size > 0 and te[0] < first_t:
            first_t = te[0]
            first_idx = i

    if first_idx is None:
        return ('both_survive', None, None)

    # State at the death event
    state = sol.y_events[first_idx][0]
    M1_at, M2_at = state[0], state[1]

    # Simultaneous death: the OTHER cell is also at its boundary when the first event fires
    if first_idx in (0, 1):  # α1 died first
        if M2_at <= M_LOW + SIMULTANEITY_TOL or M2_at >= M_HIGH - SIMULTANEITY_TOL:
            return ('simultaneous', None, None)
    else:                    # α2 died first
        if M1_at <= M_LOW + SIMULTANEITY_TOL or M1_at >= M_HIGH - SIMULTANEITY_TOL:
            return ('simultaneous', None, None)

    # Sole death -- return which boundary and the survivor's state
    if first_idx == 0: return ('cell1_dies', 1, M2_at)
    if first_idx == 1: return ('cell1_dies', 2, M2_at)
    if first_idx == 2: return ('cell2_dies', 1, M1_at)
    if first_idx == 3: return ('cell2_dies', 2, M1_at)

def run_1D_phase(M_0, ode_fn):
    """
    Integrate a solo cell's dynamics until death or T_FINAL.
    Returns 0 (survives), 1 (decays), or 2 (bursts).
    """
    # Surviving cell lands outside its own viability region on collapse
    if M_0 < M_LOW:  return 1
    if M_0 > M_HIGH: return 2

    sol = solve_ivp(ode_fn, [0, T_FINAL], [M_0], events=EVENTS_1D)

    if sol.status != 1:
        return 0  # survives the full window

    if sol.t_events[0].size > 0: return 1  # decays
    if sol.t_events[1].size > 0: return 2  # bursts
    return 0

def one_simulation(M1_0, M2_0):
    """
    Full two-phase analysis for a single initial condition.
    Returns one of the region codes 1-8 described at the top of this file.
    """
    case, boundary, survivor_state = run_2D_phase(M1_0, M2_0)

    if case == 'both_survive':
        return 2  # A^X

    if case == 'simultaneous':
        return 7

    if case == 'cell1_dies':
        outcome2 = run_1D_phase(survivor_state, cell2_alone_ODE)
        if boundary == 1 and outcome2 == 0: return 1  # α1 decays, α2 survives
        if boundary == 2 and outcome2 == 0: return 3  # α1 bursts, α2 survives
        if boundary == 1 and outcome2 == 1: return 4  # α1 decays, α2 decays
        return 8  # edge cases: α1 bursts then α2 dies; α2 bursts; etc.

    if case == 'cell2_dies':
        outcome1 = run_1D_phase(survivor_state, cell1_alone_ODE)
        if boundary == 1 and outcome1 == 1: return 5  # α2 decays, α1 decays
        if boundary == 1 and outcome1 == 2: return 6  # α2 decays, α1 bursts
        return 8  # α2 bursts (not observed in the paper) or other edge cases

    return 8

#######################################################################################
# Parallel sweep

def one_sim_indexed(args):
    i, j, M1_0, M2_0 = args
    return i, j, one_simulation(M1_0, M2_0)

def evaluate_survival(resolution):
    now = datetime.datetime.now()
    subfolder_name = now.strftime("%Y-%m-%d_%H-%M-%S")
    output_folder = os.path.join(OUTPUT_ROOT, subfolder_name)
    os.makedirs(output_folder, exist_ok=True)

    # Sweep the domain of interaction X = V_α1 ∩ V_α2 = [0.1, 10] x [0.1, 10]
    M1_grid = np.linspace(M_LOW, M_HIGH, resolution)
    M2_grid = np.linspace(M_LOW, M_HIGH, resolution)

    input_args = [
        (i, j, M1_grid[i], M2_grid[j])
        for i in range(resolution)
        for j in range(resolution)
    ]

    num_workers = max(1, mp.cpu_count() // 2)
    chunksize = max(1, len(input_args) // (num_workers * 4))
    print(f"Using {num_workers} worker processes")

    with mp.Pool(num_workers) as pool:
        results = pool.map(one_sim_indexed, input_args, chunksize=chunksize)

    outcome = np.zeros((resolution, resolution), dtype=np.int8)
    for i, j, value in results:
        outcome[i, j] = value

    # Match the notebook's orientation (np.rot90 of the [M1_idx, M2_idx] grid)
    outcome = np.rot90(outcome)

    np.save(os.path.join(output_folder, "outcome.npy"), outcome)
    np.savetxt(os.path.join(output_folder, "outcome.csv"), outcome,
               delimiter=",", fmt="%d")

#######################################################################################

if __name__ == "__main__":
    evaluate_survival(resolution=1000)