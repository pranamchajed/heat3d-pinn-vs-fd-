"""
Stage 7: Multi-Mode Temporal Convergence Verification.
======================================================
Evaluates isolated temporal convergence of Douglas-Gunn ADI and FTCS
on the paper's original four-mode harmonic benchmark:
    S_orig = {(1,1,1), (2,1,1), (1,2,1), (1,1,2)}
and separately evaluates the alternative set:
    S_alt  = {(1,1,1), (2,1,1), (1,3,1), (2,2,2)}
to analyze the special isotropic symmetry behavior of the (2,2,2) mode.

Uses the exact analytical semi-discrete reference T_semi to completely
isolate temporal truncation error O(dt^p) from spatial discretization error.
Saves results and convergence orders to outputs/v2_temporal_multimode/.
"""
import os
import sys
import json
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from solver_3d.utils import create_grid, l2_error, linf_error, get_environment_metadata
from solver_3d.ftcs_3d import solve_ftcs_3d
from solver_3d.adi_3d import solve_adi_3d
from solver_3d.analytical_3d import analytical_multi_mode_3d, analytical_semi_discrete_3d


def run_temporal_multimode(output_dir=None):
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'v2_temporal_multimode')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 95)
    print("  STAGE 7: MULTI-MODE TEMPORAL CONVERGENCE BENCHMARK")
    print("=" * 95)

    L = 1.0
    N = 32
    alpha = 1.0e-4
    t_end = 100.0  # clean Fo = 0.01 evaluation window
    bc = {'x_min': 0.0, 'x_max': 0.0, 'y_min': 0.0, 'y_max': 0.0, 'z_min': 0.0, 'z_max': 0.0}

    x, y, z, dx, dy, dz = create_grid(L, N, N, N)
    interior_slice = (slice(1, -1), slice(1, -1), slice(1, -1))

    # --- Mode Set 1: Paper Original 4-Mode Benchmark ---
    modes_orig = [
        ((1, 1, 1), 1.0),
        ((2, 1, 1), 0.5),
        ((1, 2, 1), 0.5),
        ((1, 1, 2), 0.5),
    ]
    def ic_orig(X, Y, Z):
        val = np.zeros_like(X)
        for (p, q, r), A in modes_orig:
            val += A * np.sin(p * np.pi * X / L) * np.sin(q * np.pi * Y / L) * np.sin(r * np.pi * Z / L)
        return val

    # Semi-discrete ground truth for original 4-mode
    T_semi_orig = analytical_semi_discrete_3d(x, y, z, t_end, alpha, L, modes=modes_orig)[interior_slice]

    print("\n--- [A] ORIGINAL 4-MODE BENCHMARK: {(1,1,1), (2,1,1), (1,2,1), (1,1,2)} ---")
    print(f"Grid: {N}^3 | dx = {dx:.5f} m | t_end = {t_end} s")

    # ADI temporal refinement on original 4-mode
    adi_dt_targets = [10.0, 5.0, 2.5, 1.25, 0.625]
    adi_orig_results = []
    prev_err = None
    prev_dt = None

    print(f"{'Target dt (s)':>14s} | {'Actual dt (s)':>14s} | {'Steps':>6s} | {'Actual r':>10s} | {'Temp L2 Error':>15s} | {'Observed Slope p':>18s}")
    print("-" * 88)
    for dt_t in adi_dt_targets:
        r_target = alpha * dt_t / (dx**2)
        res = solve_adi_3d(L, N, N, N, t_end, alpha, r_target=r_target, T_init=ic_orig, bc=bc)
        T_num = res['T_final'][interior_slice]
        err_l2 = l2_error(T_num, T_semi_orig)

        slope = np.nan
        if prev_err is not None:
            slope = np.log(prev_err / err_l2) / np.log(prev_dt / res['dt'])

        adi_orig_results.append({
            'target_dt': dt_t,
            'actual_dt': res['dt'],
            'steps': res['num_steps'],
            'r_actual': res['r'],
            'err_temporal_l2': float(err_l2),
            'slope_p': float(slope) if not np.isnan(slope) else None,
        })
        slope_str = f"{slope:18.2f}" if not np.isnan(slope) else "                --"
        print(f"{dt_t:14.3f} | {res['dt']:14.6f} | {res['num_steps']:6d} | {res['r']:10.4f} | {err_l2:15.6e} | {slope_str}")
        prev_err = err_l2
        prev_dt = res['dt']

    # --- Mode Set 2: Alternative 4-Mode with Isotropic (2,2,2) Mode ---
    modes_alt = [
        ((1, 1, 1), 1.0),
        ((2, 1, 1), 0.5),
        ((1, 3, 1), 0.5),
        ((2, 2, 2), 0.5),
    ]
    def ic_alt(X, Y, Z):
        val = np.zeros_like(X)
        for (p, q, r), A in modes_alt:
            val += A * np.sin(p * np.pi * X / L) * np.sin(q * np.pi * Y / L) * np.sin(r * np.pi * Z / L)
        return val

    T_semi_alt = analytical_semi_discrete_3d(x, y, z, t_end, alpha, L, modes=modes_alt)[interior_slice]

    print("\n--- [B] ALTERNATIVE BENCHMARK (with isotropic (2,2,2) mode): {(1,1,1), (2,1,1), (1,3,1), (2,2,2)} ---")
    print(f"Grid: {N}^3 | dx = {dx:.5f} m | t_end = {t_end} s")

    adi_alt_results = []
    prev_err = None
    prev_dt = None

    print(f"{'Target dt (s)':>14s} | {'Actual dt (s)':>14s} | {'Steps':>6s} | {'Actual r':>10s} | {'Temp L2 Error':>15s} | {'Observed Slope p':>18s}")
    print("-" * 88)
    for dt_t in adi_dt_targets:
        r_target = alpha * dt_t / (dx**2)
        res = solve_adi_3d(L, N, N, N, t_end, alpha, r_target=r_target, T_init=ic_alt, bc=bc)
        T_num = res['T_final'][interior_slice]
        err_l2 = l2_error(T_num, T_semi_alt)

        slope = np.nan
        if prev_err is not None:
            slope = np.log(prev_err / err_l2) / np.log(prev_dt / res['dt'])

        adi_alt_results.append({
            'target_dt': dt_t,
            'actual_dt': res['dt'],
            'steps': res['num_steps'],
            'r_actual': res['r'],
            'err_temporal_l2': float(err_l2),
            'slope_p': float(slope) if not np.isnan(slope) else None,
        })
        slope_str = f"{slope:18.2f}" if not np.isnan(slope) else "                --"
        print(f"{dt_t:14.3f} | {res['dt']:14.6f} | {res['num_steps']:6d} | {res['r']:10.4f} | {err_l2:15.6e} | {slope_str}")
        prev_err = err_l2
        prev_dt = res['dt']

    # --- Mode Set 3: Pure Isotropic (2,2,2) Mode Isolation ---
    modes_222 = [((2, 2, 2), 1.0)]
    def ic_222(X, Y, Z):
        return np.sin(2 * np.pi * X / L) * np.sin(2 * np.pi * Y / L) * np.sin(2 * np.pi * Z / L)

    T_semi_222 = analytical_semi_discrete_3d(x, y, z, t_end, alpha, L, modes=modes_222)[interior_slice]

    print("\n--- [C] ISOLATED ISOTROPIC (2,2,2) MODE BEHAVIOR ---")
    adi_222_results = []
    prev_err = None
    prev_dt = None

    print(f"{'Target dt (s)':>14s} | {'Actual dt (s)':>14s} | {'Steps':>6s} | {'Actual r':>10s} | {'Temp L2 Error':>15s} | {'Observed Slope p':>18s}")
    print("-" * 88)
    for dt_t in adi_dt_targets:
        r_target = alpha * dt_t / (dx**2)
        res = solve_adi_3d(L, N, N, N, t_end, alpha, r_target=r_target, T_init=ic_222, bc=bc)
        T_num = res['T_final'][interior_slice]
        err_l2 = l2_error(T_num, T_semi_222)

        slope = np.nan
        if prev_err is not None:
            slope = np.log(prev_err / err_l2) / np.log(prev_dt / res['dt'])

        adi_222_results.append({
            'target_dt': dt_t,
            'actual_dt': res['dt'],
            'steps': res['num_steps'],
            'r_actual': res['r'],
            'err_temporal_l2': float(err_l2),
            'slope_p': float(slope) if not np.isnan(slope) else None,
        })
        slope_str = f"{slope:18.2f}" if not np.isnan(slope) else "                --"
        print(f"{dt_t:14.3f} | {res['dt']:14.6f} | {res['num_steps']:6d} | {res['r']:10.4f} | {err_l2:15.6e} | {slope_str}")
        prev_err = err_l2
        prev_dt = res['dt']

    # Save to disk
    json_path = os.path.join(output_dir, 'temporal_multimode_summary.json')
    meta = {
        'grid': {'N': N, 'L': L, 'dx': float(dx), 'alpha': alpha, 't_end': t_end},
        'original_4mode': {
            'modes': [list(m[0]) for m in modes_orig],
            'results': adi_orig_results,
            'asymptotic_slope': adi_orig_results[-1]['slope_p'],
        },
        'alternative_4mode': {
            'modes': [list(m[0]) for m in modes_alt],
            'results': adi_alt_results,
            'asymptotic_slope': adi_alt_results[-1]['slope_p'],
        },
        'isolated_222_mode': {
            'modes': [[2, 2, 2]],
            'results': adi_222_results,
            'asymptotic_slope': adi_222_results[-1]['slope_p'],
        },
        'environment': get_environment_metadata(),
    }
    with open(json_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved Multi-Mode Temporal Convergence summary to: {json_path}")


if __name__ == '__main__':
    run_temporal_multimode()
