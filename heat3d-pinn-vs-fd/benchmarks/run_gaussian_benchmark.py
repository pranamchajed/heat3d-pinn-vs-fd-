"""
Stage 4: Gaussian Non-Eigenmode Validation Benchmark.
====================================================
Evaluates FTCS and Douglas-Gunn ADI solvers on a non-harmonic 3D Gaussian
initial temperature distribution on [0, 1]^3:
    T_0(x, y, z) = T_max * exp(-[(x - x0)^2 + (y - y0)^2 + (z - z0)^2] / (2 * sigma^2))

Compares against two separate reference standards:
1. Exact Semi-Discrete Reference (via 3D DST Type 1) to isolate pure temporal error.
2. Exact Continuous Spectral Series Reference (via Gauss-Legendre quadrature) to evaluate combined spatial+temporal error.

Inspects high-frequency damping behavior of ADI at large Fourier numbers.
Saves all data to outputs/v2_gaussian/.
"""
import os
import sys
import json
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from solver_3d.utils import (
    create_grid,
    l2_error,
    linf_error,
    mae_error,
    get_environment_metadata,
)
from solver_3d.ftcs_3d import solve_ftcs_3d
from solver_3d.adi_3d import solve_adi_3d
from solver_3d.analytical_3d import gaussian_exact_series_3d, gaussian_semi_discrete_3d


def run_gaussian_benchmark(output_dir=None):
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'v2_gaussian')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 95)
    print("  STAGE 4: GAUSSIAN NON-EIGENMODE VALIDATION BENCHMARK")
    print("=" * 95)

    L = 1.0
    N = 32
    alpha = 1.0e-4
    t_end = 50.0  # physical evaluation window Fo = 0.005
    T_max = 100.0
    x0, y0, z0 = 0.5, 0.5, 0.5
    sigma = 0.1
    bc = {'x_min': 0.0, 'x_max': 0.0, 'y_min': 0.0, 'y_max': 0.0, 'z_min': 0.0, 'z_max': 0.0}

    x, y, z, dx, dy, dz = create_grid(L, N, N, N)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    interior_slice = (slice(1, -1), slice(1, -1), slice(1, -1))

    # Evaluate boundary value compatibility
    d_boundary = 0.5  # distance from center to faces
    expected_bc_val = T_max * np.exp(- (d_boundary**2) / (2.0 * sigma**2))
    print(f"Gaussian configuration: center=({x0},{y0},{z0}), sigma={sigma}, T_max={T_max}°C")
    print(f"Theoretical temperature at nearest face boundary: {expected_bc_val:.6e}°C")
    print(f"Residual boundary compatibility ratio: {expected_bc_val / T_max:.4e} (< 4e-6)")

    # Initial condition callable
    ic_func = lambda x_arr, y_arr, z_arr: T_max * np.exp(
        - ((x_arr - x0)**2 + (y_arr - y0)**2 + (z_arr - z0)**2) / (2.0 * sigma**2)
    )

    # 1. Compute Exact References
    print("\n[1/3] Computing Reference Solutions at t = 50.0 s...")
    T_ref_continuous = gaussian_exact_series_3d(x, y, z, t_end, alpha, L, T_max=T_max,
                                                center=(x0, y0, z0), sigma=sigma, n_modes=40)
    T_ref_semidiscrete = gaussian_semi_discrete_3d(x, y, z, t_end, alpha, L, T_max=T_max,
                                                   center=(x0, y0, z0), sigma=sigma)

    spatial_disc_err_l2 = l2_error(T_ref_semidiscrete[interior_slice], T_ref_continuous[interior_slice])
    print(f"  Exact Continuous Peak T:    {T_ref_continuous.max():.4f}°C")
    print(f"  Exact Semi-Discrete Peak T: {T_ref_semidiscrete.max():.4f}°C")
    print(f"  Spatial Discretization Contamination (Continuous vs Semi-Discrete): {spatial_disc_err_l2*100:.4f}%")

    # 2. FTCS Solver on Gaussian
    print("\n[2/3] Executing FTCS Solver (r_target = 0.15)...")
    res_ftcs = solve_ftcs_3d(L, N, N, N, t_end, alpha, r_target=0.15, T_init=ic_func, bc=bc)
    T_ftcs = res_ftcs['T_final']

    err_ftcs_temp_l2 = l2_error(T_ftcs[interior_slice], T_ref_semidiscrete[interior_slice])
    err_ftcs_tot_l2 = l2_error(T_ftcs[interior_slice], T_ref_continuous[interior_slice])
    err_ftcs_tot_linf = linf_error(T_ftcs[interior_slice], T_ref_continuous[interior_slice])

    print(f"  FTCS: Steps={res_ftcs['num_steps']}, dt={res_ftcs['dt']:.6f}s, r_actual={res_ftcs['r']:.6f}")
    print(f"  Temporal Error (vs Semi): {err_ftcs_temp_l2*100:.4f}%")
    print(f"  Total Error (vs Cont):    {err_ftcs_tot_l2*100:.4f}% | Max Abs: {err_ftcs_tot_linf:.4e}°C")

    # 3. Douglas-Gunn ADI across varying Fourier numbers
    print("\n[3/3] Executing Douglas-Gunn ADI across escalating Fourier numbers...")
    adi_r_targets = [0.15, 0.50, 1.00, 2.00, 5.00, 10.00]
    adi_results = []

    for r_t in adi_r_targets:
        res_adi = solve_adi_3d(L, N, N, N, t_end, alpha, r_target=r_t, T_init=ic_func, bc=bc)
        T_adi = res_adi['T_final']

        err_temp_l2 = l2_error(T_adi[interior_slice], T_ref_semidiscrete[interior_slice])
        err_tot_l2 = l2_error(T_adi[interior_slice], T_ref_continuous[interior_slice])
        err_tot_linf = linf_error(T_adi[interior_slice], T_ref_continuous[interior_slice])
        err_tot_mae = mae_error(T_adi[interior_slice], T_ref_continuous[interior_slice])

        # High-frequency damping inspection: check for unphysical oscillations or overshoot
        peak_T = float(T_adi.max())
        min_T = float(T_adi.min())

        adi_results.append({
            'r_target': r_t,
            'r_actual': res_adi['r'],
            'dt': res_adi['dt'],
            'num_steps': res_adi['num_steps'],
            'wall_time': res_adi['wall_time'],
            'err_temporal_l2_pct': float(err_temp_l2 * 100),
            'err_total_l2_pct': float(err_tot_l2 * 100),
            'err_total_linf': float(err_tot_linf),
            'err_total_mae': float(err_tot_mae),
            'peak_T': peak_T,
            'min_T': min_T,
            'T_final': T_adi,
        })
        print(f"  ADI r={r_t:5.2f} (actual {res_adi['r']:6.4f}, {res_adi['num_steps']:4d} steps): "
              f"Temp Err = {err_temp_l2*100:7.4f}% | Tot Err = {err_tot_l2*100:7.4f}% | Peak T = {peak_T:.4f}°C")

    # Summary Table
    print("\n" + "=" * 105)
    print("  GAUSSIAN NON-EIGENMODE VALIDATION RESULTS SUMMARY (N=32, t=50s)")
    print("=" * 105)
    print(f"{'Method / Scheme':<20s} | {'r (actual)':<10s} | {'Steps':<6s} | {'dt (s)':<10s} | {'Temp L2 (%)':<12s} | {'Total L2 (%)':<12s} | {'Max Error (°C)':<14s}")
    print("-" * 105)
    print(f"{'FTCS (Explicit)':<20s} | {res_ftcs['r']:<10.4f} | {res_ftcs['num_steps']:<6d} | {res_ftcs['dt']:<10.4f} | {err_ftcs_temp_l2*100:<12.4f} | {err_ftcs_tot_l2*100:<12.4f} | {err_ftcs_tot_linf:<14.4e}")
    for item in adi_results:
        label = f"ADI (r_target={item['r_target']})"
        print(f"{label:<20s} | {item['r_actual']:<10.4f} | {item['num_steps']:<6d} | {item['dt']:<10.4f} | {item['err_temporal_l2_pct']:<12.4f} | {item['err_total_l2_pct']:<12.4f} | {item['err_total_linf']:<14.4e}")
    print("=" * 105)

    # Save to disk
    npz_path = os.path.join(output_dir, 'gaussian_benchmark_results.npz')
    np.savez_compressed(
        npz_path,
        x=x, y=y, z=z,
        T_ref_continuous=T_ref_continuous,
        T_ref_semidiscrete=T_ref_semidiscrete,
        T_ftcs=T_ftcs,
        adi_T_r015=adi_results[0]['T_final'],
        adi_T_r050=adi_results[1]['T_final'],
        adi_T_r100=adi_results[2]['T_final'],
    )

    json_path = os.path.join(output_dir, 'gaussian_benchmark_summary.json')
    meta = {
        'problem': {
            'type': '3D_Gaussian_heat_packet',
            'L': L, 'N': N, 't_end': t_end, 'alpha': alpha,
            'T_max': T_max, 'center': [x0, y0, z0], 'sigma': sigma,
            'boundary_compatibility_ratio': float(expected_bc_val / T_max),
        },
        'references': {
            'spatial_discretization_l2_pct': float(spatial_disc_err_l2 * 100),
            'continuous_peak_T': float(T_ref_continuous.max()),
            'semidiscrete_peak_T': float(T_ref_semidiscrete.max()),
        },
        'FTCS': {
            'r_target': 0.15,
            'r_actual': res_ftcs['r'],
            'num_steps': res_ftcs['num_steps'],
            'dt': res_ftcs['dt'],
            'err_temporal_l2_pct': float(err_ftcs_temp_l2 * 100),
            'err_total_l2_pct': float(err_ftcs_tot_l2 * 100),
            'err_total_linf': float(err_ftcs_tot_linf),
        },
        'ADI': [{k: v for k, v in item.items() if k != 'T_final'} for item in adi_results],
        'environment': get_environment_metadata(),
    }
    with open(json_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved Gaussian validation results to:\n  - {npz_path}\n  - {json_path}")


if __name__ == '__main__':
    run_gaussian_benchmark()
