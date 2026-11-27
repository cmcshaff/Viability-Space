# Survival Zoom Sampler - Behaving Cell
#
# DESCRIPTION: Evaluates survival outcomes on a fine ("zoomed-in") 2D grid of
# initial [M1], [M2] values at a single fixed slice X = 10, saving the result
# to a CSV.
#
# Outcome codes (kept from the original zoom script):
#  -1 -> outside V_alpha
#   1 -> T'_1: dies via v1_alpha ([M1] drops to 0.1)
#   0 -> T'_2: dies via v2_alpha ([M2] drops to 0.1)
#   2 -> T'_3: dies via v3_alpha ([M1] + [M2] reaches 20)
#   3 -> A':   asymptotically viable

    # The above mappings look different, but only because I settled on which values 
    # would give the colors I wanted in the Mathematica notebook, so I decided to just
    # go ahead and apply them here so I would not need to remap them again.

#######################################################################################

import numpy as np
from scipy.integrate import solve_ivp
import math
from multiprocessing import Pool, cpu_count

# Parameters (Table I, Behaving Cell column)
R_CHEMICAL = 0.04
K1 = 4
H1 = 3
KD = 0.05
K2 = 0.5
H2 = 20
R_SPATIAL = 2

# Viability constraint thresholds
M_LOW = 0.1
M_SUM_HIGH = 20

# Simulation settings
T_FINAL = 800          
MAX_STEP = 0.1

#######################################################################################
# Behaving cell ODE (paper notation; Eqns. 38-41, 51-53)

def behaving_cell_ODE(t, vec):
    M1, M2, X = vec

    F1 = 10 / (0.2 + math.exp(-0.4 * X - 0.22))
    F2 = 10 / (0.2 + math.exp( 0.4 * X - 0.22))

    dM1dt = R_CHEMICAL * (M2**H1 / (K1**H1 + M2**H1)) * F1 - KD * M1
    dM2dt = R_CHEMICAL * (M1**H1 / (K1**H1 + M1**H1)) * F2 - KD * M2

    ratio = ((M1 - M2) / (M1 + M2) + 1) / 2
    dXdt = R_SPATIAL * (K2**H2 / (K2**H2 + ratio**H2) - 0.5)

    return (dM1dt, dM2dt, dXdt)

#######################################################################################
# Event functions

def event_v1(t, vec): return vec[0] - M_LOW
event_v1.terminal = True
event_v1.direction = -1

def event_v2(t, vec): return vec[1] - M_LOW
event_v2.terminal = True
event_v2.direction = -1

def event_v3(t, vec): return (vec[0] + vec[1]) - M_SUM_HIGH
event_v3.terminal = True
event_v3.direction = 1

EVENTS = [event_v1, event_v2, event_v3]

#######################################################################################
# Single-trajectory survival classifier

def survival_traj(M1_0, M2_0, X_0):
    if M1_0 < M_LOW or M2_0 < M_LOW or (M1_0 + M2_0) > M_SUM_HIGH:
        return -1

    sol = solve_ivp(
        behaving_cell_ODE,
        [0, T_FINAL],
        [M1_0, M2_0, X_0],
        events=EVENTS,
        max_step=MAX_STEP,
    )

    if sol.status == 1:
        if sol.t_events[0].size > 0: return 1
        if sol.t_events[1].size > 0: return 0
        if sol.t_events[2].size > 0: return 2

    return 3

#######################################################################################
# Parallel worker

def survival_traj_indexed(params):
    i, j, M1_0, M2_0, X_0 = params
    return i, j, survival_traj(M1_0, M2_0, X_0)

#######################################################################################
# Main: single zoomed-in slice at X = 10

def main():
    resolution = 400
    X_slice = 10.0

    #M1_grid = np.linspace(5.75, 5.76, resolution)
    #M2_grid = np.linspace(2.33, 2.34, resolution)

    #M1_grid = np.linspace(5.7, 6.3, resolution)
    #M2_grid = np.linspace(2.2, 2.8, resolution)

    #M1_grid = np.linspace(5.86, 5.88, resolution)
    #M2_grid = np.linspace(2.32, 2.34, resolution)

    M1_grid = np.linspace(5.4, 6.0, resolution)
    M2_grid = np.linspace(1.9, 2.5, resolution)

    input_args = [
        (i, j, M1_grid[i], M2_grid[j], X_slice)
        for i in range(resolution)
        for j in range(resolution)
    ]

    survival = np.zeros((resolution, resolution), dtype=np.int8)

    num_workers = cpu_count()
    print(f"Using {num_workers} CPU cores")

    with Pool(num_workers) as pool:
        results = pool.map(survival_traj_indexed, input_args)

    # rows -> [M2] index, columns -> [M1] index (no flip, matches your original)
    for i, j, val in results:
        survival[j, i] = val

    #np.savetxt("survival_X_10_zoom2.csv", survival, delimiter=",", fmt="%d")
    np.savetxt(r"C:\Research\Code\Viability-Space\Analyses - GitHub\BehavingCellAnalysis\Numerical Sweep\survival_X_10_zoom2v2_T800.csv",
        survival, delimiter=",", fmt="%d")
    print("Simulation completed and results saved!")

#######################################################################################

if __name__ == "__main__":
    main()