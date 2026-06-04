# 2D Survival Sampler - Single Cell (no behavior)
# Connor McShaffrey
#
# DESCRIPTION: Samples survival outcomes for the single-cell physiology model
# (Section VI.A, Eqns. 38-48). Runs two sweeps:
#   (1) Full plot: [M1], [M2] in [0, 20] (Fig. 5(a))
#   (2) Zoom around the ordering point o = (0.1, 0.1) (Fig. 5(d))
#
# Outcome codes:
#   0 -> outside V_alpha   (initial condition is infeasible)
#   1 -> T'_1: dies via v1_alpha ([M1] drops to 0.1)
#   2 -> T'_2: dies via v2_alpha ([M2] drops to 0.1)
#   3 -> T'_3: dies via v3_alpha ([M1] + [M2] reaches 20)
#   4 -> A':   asymptotically viable (survives full window)

    # Please note that each survival outcome is mapped to a distinct value to differentiate
    # it from other survival outcomes. The actual value it is mapped to does not actually
    # matter. Therefore, in the Mathematica notebooks these are sometimes remapped simply
    # for the sake of shading regions in a way that makes them easier to distinguish. 

#######################################################################################

import numpy as np
from scipy.integrate import solve_ivp
import os
import multiprocessing as mp
import datetime

# Parameters (Table I, Single Cell column) 
R_CHEMICAL = 0.04
K1 = 4
H1 = 3
KD = 0.05
F1 = 28
F2 = 6

# Viability constraint thresholds 
M_LOW = 0.1
M_SUM_HIGH = 20

# Simulation settings 
T_FINAL = 800
OUTPUT_ROOT = r"C:\Users\user\Desktop\Viab_Decomp\PRX Life Figs\Data\Single Cell Data"

#######################################################################################
# Single cell ODE (paper notation; Eqns. 38-41)

def single_cell_ODE(t, vec):
    M1, M2 = vec

    dM1dt = R_CHEMICAL * (M2**H1 / (K1**H1 + M2**H1)) * F1 - KD * M1
    dM2dt = R_CHEMICAL * (M1**H1 / (K1**H1 + M1**H1)) * F2 - KD * M2

    return (dM1dt, dM2dt)

#######################################################################################
# Event functions; direction filters skip irrelevant zero-crossings

def event_v1(t, vec):
    return vec[0] - M_LOW
event_v1.terminal = True
event_v1.direction = -1

def event_v2(t, vec):
    return vec[1] - M_LOW
event_v2.terminal = True
event_v2.direction = -1

def event_v3(t, vec):
    return (vec[0] + vec[1]) - M_SUM_HIGH
event_v3.terminal = True
event_v3.direction = 1

EVENTS = [event_v1, event_v2, event_v3]

#######################################################################################
# Single-trajectory survival classifier

def survival_traj(M1_0, M2_0):

    # Infeasible starts (outside V_alpha)
    if M1_0 < M_LOW or M2_0 < M_LOW or (M1_0 + M2_0) > M_SUM_HIGH:
        return 0

    sol = solve_ivp(
        single_cell_ODE,
        [0, T_FINAL],
        [M1_0, M2_0],
        events=EVENTS,
    )

    if sol.status == 1:
        if sol.t_events[0].size > 0:
            return 1  # T'_1
        if sol.t_events[1].size > 0:
            return 2  # T'_2
        if sol.t_events[2].size > 0:
            return 3  # T'_3

    return 4  # A' (asymptotically viable)

#######################################################################################
# Parallel worker

def survival_traj_indexed(params):
    i, j, M1_0, M2_0 = params
    return i, j, survival_traj(M1_0, M2_0)

#######################################################################################
# Sweep a rectangular region of state space and save the outcome grid

def evaluate_survival(M1_range, M2_range, resolution, label, output_folder):
    print(f"Evaluating sweep '{label}': "
          f"[M1] in {M1_range}, [M2] in {M2_range}, "
          f"{resolution} x {resolution}")

    M1_grid = np.linspace(M1_range[0], M1_range[1], resolution)
    M2_grid = np.linspace(M2_range[0], M2_range[1], resolution)

    input_args = [
        (i, j, M1_grid[i], M2_grid[j])
        for i in range(resolution)
        for j in range(resolution)
    ]

    num_workers = max(1, mp.cpu_count() // 2)
    chunksize = max(1, len(input_args) // (num_workers * 4))

    with mp.Pool(num_workers) as pool:
        results = pool.map(survival_traj_indexed, input_args, chunksize=chunksize)

    survival = np.zeros((resolution, resolution), dtype=np.int8)
    for i, j, value in results:
        survival[i, j] = value

    # Flip so [M2] increases upward
    survival = np.flipud(survival)

    npy_file = os.path.join(output_folder, f"survival_{label}.npy")
    csv_file = os.path.join(output_folder, f"survival_{label}.csv")
    np.save(npy_file, survival)
    np.savetxt(csv_file, survival, delimiter=",", fmt="%d")

#######################################################################################

if __name__ == "__main__":
    now = datetime.datetime.now()
    subfolder_name = now.strftime("%Y-%m-%d_%H-%M-%S")
    output_folder = os.path.join(OUTPUT_ROOT, subfolder_name)
    os.makedirs(output_folder, exist_ok=True)

    print(f"Using {max(1, mp.cpu_count() // 2)} worker processes")

    # (1) Full sweep: Fig. 5(a)
    #evaluate_survival(
    #    M1_range=(0, 20),
    #    M2_range=(0, 20),
    #    resolution=1000,
    #    label="full",
    #    output_folder=output_folder,
    #)

    # (2) Zoom around the ordering point o = (0.1, 0.1): Fig. 5(d)
    evaluate_survival(
        M1_range=(0, 1),
        M2_range=(0, 1),
        resolution=400,
        label="zoom",
        output_folder=output_folder,
    )