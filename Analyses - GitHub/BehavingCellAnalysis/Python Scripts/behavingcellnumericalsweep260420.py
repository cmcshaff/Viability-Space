# 3D Survival Sampler - Behaving Cell
# Connor McShaffrey
#
# DESCRIPTION: Generates 2D slices of survival outcomes for the behaving cell
# model, saving data for each slice in X.
#
# Outcome codes:
#   0 -> outside V_alpha
#   1 -> T'_1: dies via v1_alpha ([M1] drops to 0.1)
#   2 -> T'_2: dies via v2_alpha ([M2] drops to 0.1)
#   3 -> T'_3: dies via v3_alpha ([M1] + [M2] reaches 20)
#   4 -> A':   asymptotically viable

    # Please note that each survival outcome is mapped to a distinct value to differentiate
    # it from other survival outcomes. The actual value it is mapped to does not actually
    # matter. Therefore, in the Mathematica notebooks these are sometimes remapped simply
    # for the sake of shading regions in a way that makes them easier to distinguish. 

#######################################################################################

import numpy as np
from scipy.integrate import solve_ivp
import math
import os
import multiprocessing as mp
import datetime
import time

# --- Parameters (Table I, Behaving Cell column) ------------------------------
R_CHEMICAL = 0.04
K1 = 4
H1 = 3
KD = 0.05
K2 = 0.5
H2 = 20
R_SPATIAL = 2

# --- Viability constraint thresholds -----------------------------------------
M_LOW = 0.1
M_SUM_HIGH = 20

# --- Simulation settings -----------------------------------------------------
T_FINAL = 200
MAX_STEP = 0.1
OUTPUT_ROOT = r"C:\Users\conno\OneDrive\Desktop\VSDdata\BehavingCell"

#######################################################################################
# Behaving cell ODE (paper notation; Eqns. 38-41, 51-53)

def behaving_cell_ODE(t, vec):
    M1, M2, X = vec

    F1 = 10 / (0.2 + math.exp(-0.4 * X - 0.22))
    F2 = 10 / (0.2 + math.exp( 0.4 * X - 0.22))

    dM1dt = R_CHEMICAL * (M2**H1 / (K1**H1 + M2**H1)) * F1 - KD * M1
    dM2dt = R_CHEMICAL * (M1**H1 / (K1**H1 + M1**H1)) * F2 - KD * M2

    ratio = ((M1 - M2) / (M1 + M2 + 1e-12) + 1) / 2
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
        return 0

    sol = solve_ivp(
        behaving_cell_ODE,
        [0, T_FINAL],
        [M1_0, M2_0, X_0],
        events=EVENTS,
        max_step=MAX_STEP,
    )

    if sol.status == 1:
        if sol.t_events[0].size > 0: return 1
        if sol.t_events[1].size > 0: return 2
        if sol.t_events[2].size > 0: return 3

    return 4

#######################################################################################
# Parallel worker

def survival_traj_indexed(params):
    i, j, M1_0, M2_0, X_0 = params
    return i, j, survival_traj(M1_0, M2_0, X_0)

#######################################################################################
# Main sweep: loop over slices, one persistent pool

def evaluate_survival(X_values, resolution):
    now = datetime.datetime.now()
    subfolder_name = now.strftime("%Y-%m-%d_%H-%M-%S")
    output_folder = os.path.join(OUTPUT_ROOT, subfolder_name)
    os.makedirs(output_folder, exist_ok=True)

    M1_grid = np.linspace(0, 20, resolution)
    M2_grid = np.linspace(0, 20, resolution)

    num_workers = max(1, mp.cpu_count())
    total_points = resolution * resolution
    progress_interval = max(1000, total_points // 20)  # print ~20 updates per slice
    print(f"Using {num_workers} worker processes", flush=True)

    with mp.Pool(num_workers) as pool:
        for X_slice in X_values:
            slice_start = time.time()
            print(f"\nEvaluating slice X = {X_slice}", flush=True)

            input_args = [
                (i, j, M1_grid[i], M2_grid[j], X_slice)
                for i in range(resolution)
                for j in range(resolution)
            ]
            chunksize = max(1, total_points // (num_workers * 50))

            survival = np.zeros((resolution, resolution), dtype=np.int8)
            count = 0
            last_print = 0
            for i, j, val in pool.imap_unordered(
                survival_traj_indexed, input_args, chunksize=chunksize
            ):
                survival[i, j] = val
                count += 1
                if count - last_print >= progress_interval:
                    elapsed = time.time() - slice_start
                    rate = count / elapsed
                    eta = (total_points - count) / rate if rate > 0 else float('inf')
                    print(f"  {count}/{total_points} "
                          f"({100*count/total_points:.1f}%)  "
                          f"{rate:.0f} pts/s  ETA {eta:.0f}s",
                          flush=True)
                    last_print = count

            # Flip so [M2] increases upward
            survival = np.flipud(survival)

            #np.save(os.path.join(output_folder, f"survival_X_{X_slice}.npy"), survival)
            np.savetxt(os.path.join(output_folder, f"survival_X_{X_slice}.csv"),
                       survival, delimiter=",", fmt="%d")

            print(f"  Saved. Slice took {time.time()-slice_start:.0f}s", flush=True)

#######################################################################################

if __name__ == "__main__":
    X_values = [-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0]
    resolution = 1000

    evaluate_survival(X_values, resolution)
