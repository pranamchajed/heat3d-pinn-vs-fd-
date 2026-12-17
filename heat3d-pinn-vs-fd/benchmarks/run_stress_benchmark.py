"""
Stage 6: ADI Multi-Rate, Fourier Number Exploration & Stress Test Audit.
========================================================================
Audits the Douglas-Gunn ADI solver across a comprehensive range of Fourier
mesh numbers r in {0.15, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0}.

Key Scientific Objectives:
1. Stability vs Boundedness:
   - Compare explicit FTCS (CFL limit r <= 1/6) against Douglas-Gunn ADI.
   - Confirm FTCS numerical blow-up (overflow/NaN) for r >= 0.5.
   - Confirm ADI empirical boundedness (all values finite, strictly bounded)
     up to r = 100 (600x explicit CFL limit).
2. Distinction of Formal von Neumann Stability vs Boundary Splitting:
   - von Neumann amplification factor |xi(k)| <= 1 is mathematically proven
     unconditionally for periodic/Cauchy boundary conditions.
   - Under homogeneous Dirichlet BCs, intermediate boundary conditions
     T* = T** = 0 match boundary values, preserving O(dt^2) splitting consistency.
3. Accuracy Degradation Quantification:
   - Measure error vs r at fixed t_end = 100s.
   - Quantify temporal truncation error growth and empirical scaling rate.

Outputs:
  outputs/v2_stress/stress_benchmark_summary.json
"""
import os
import sys
import json
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from solver_3d.utils import create_grid, l2_error, linf_error, get_environment_metadata
from solver_3d.analytical_3d import analytical_single_mode_3d
from solver_3d.ftcs_3d import solve_ftcs_3d
from solver_3d.adi_3d import solve_adi_3d


def run_stress_benchmark(output_dir=None):
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, "outputs", "v2_stress")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 105)
    print("  STAGE 6: ADI MULTI-RATE & FOURIER NUMBER STRESS AUDIT")
    print("=" * 105)

    L = 1.0
    N = 20
    alpha = 1.0e-4
    t_end = 100.0
    cfl_limit = 1.0 / 6.0
    bc = {'x_min': 0.0, 'x_max': 0.0, 'y_min': 0.0, 'y_max': 0.0, 'z_min': 0.0, 'z_max': 0.0}
    ic = lambda X, Y, Z: np.sin(np.pi * X / L) * np.sin(np.pi * Y / L) * np.sin(np.pi * Z / L)

    x, y, z, dx, _, _ = create_grid(L, N, N, N)
    T_exact_end = analytical_single_mode_3d(x, y, z, t_end, alpha, L)

    r_test_list = [0.15, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]

    # Test 1: Fixed t_end = 100s across Fourier numbers
    print(f"\n--- Part 1: Fixed Horizon Evolution (t_end = {t_end:.1f} s, Grid {N}x{N}x{N}) ---")
    print(f"{'Target r':<9} | {'Actual r':<9} | {'CFL Ratio':<11} | {'Steps':<7} | {'dt (s)':<9} | "
          f"{'ADI Rel L2':<12} | {'ADI Linf':<11} | {'FTCS Status':<12} | {'ADI Status':<10}")
    print("-" * 105)

    fixed_horizon_results = []

    for r_target in r_test_list:
        # ADI Solve
        res_adi = solve_adi_3d(L, N, N, N, t_end, alpha, r_target=r_target, T_init=ic, bc=bc)
        T_adi = res_adi['T_final']
        r_act = res_adi['r']
        dt_act = res_adi['dt']
        steps = res_adi['num_steps']

        # Check ADI boundedness
        has_nan_adi = np.isnan(T_adi).any()
        has_inf_adi = np.isinf(T_adi).any()
        err_adi_l2 = float(l2_error(T_adi[1:-1, 1:-1, 1:-1], T_exact_end[1:-1, 1:-1, 1:-1]))
        err_adi_linf = float(linf_error(T_adi[1:-1, 1:-1, 1:-1], T_exact_end[1:-1, 1:-1, 1:-1]))
        status_adi = "BOUNDED" if (not has_nan_adi and not has_inf_adi and err_adi_linf < 1.0) else "UNBOUNDED"

        # FTCS Solve (at same actual r)
        try:
            res_ftcs = solve_ftcs_3d(L, N, N, N, t_end, alpha, r_target=r_target, T_init=ic, bc=bc)
            T_ftcs = res_ftcs['T_final']
            has_nan_ftcs = np.isnan(T_ftcs).any()
            has_inf_ftcs = np.isinf(T_ftcs).any()
            max_val = float(np.max(np.abs(T_ftcs))) if not has_nan_ftcs else float('nan')
            if has_nan_ftcs or has_inf_ftcs or max_val > 10.0:
                ftcs_status = "BLOW-UP"
                ftcs_l2 = None
            else:
                ftcs_status = "STABLE"
                ftcs_l2 = float(l2_error(T_ftcs[1:-1, 1:-1, 1:-1], T_exact_end[1:-1, 1:-1, 1:-1]))
        except Exception as e:
            ftcs_status = f"FAILED ({type(e).__name__})"
            ftcs_l2 = None

        cfl_ratio = r_act / cfl_limit
        print(f"{r_target:<9.2f} | {r_act:<9.4f} | {cfl_ratio:<10.1f}x | {steps:<7d} | {dt_act:<9.4f} | "
              f"{err_adi_l2:<12.4e} | {err_adi_linf:<11.4e} | {ftcs_status:<12} | {status_adi:<10}")

        fixed_horizon_results.append({
            'r_target': r_target,
            'r_actual': r_act,
            'ratio_to_cfl': cfl_ratio,
            'num_steps': steps,
            'dt': dt_act,
            'adi_rel_l2': err_adi_l2,
            'adi_linf': err_adi_linf,
            'adi_status': status_adi,
            'ftcs_status': ftcs_status,
            'ftcs_rel_l2': ftcs_l2,
        })

    # Test 2: Fixed Step Count = 5 (exact matching of target r without step rounding)
    print(f"\n--- Part 2: Exact Fixed-Step Stress Test (num_steps = 5, variable horizon) ---")
    print(f"{'Target r':<9} | {'CFL Ratio':<11} | {'dt (s)':<9} | {'t_end (s)':<11} | {'Rel L2 Error':<14} | {'Linf Error':<14} | {'Status':<10}")
    print("-" * 90)

    fixed_steps_results = []
    num_fixed = 5
    for r_target in r_test_list:
        dt_val = r_target * (dx ** 2) / alpha
        t_span = num_fixed * dt_val
        res = solve_adi_3d(L, N, N, N, t_span, alpha, r_target=r_target, T_init=ic, bc=bc)
        T_res = res['T_final']
        T_exact_span = analytical_single_mode_3d(x, y, z, t_span, alpha, L)

        has_nan = np.isnan(T_res).any()
        has_inf = np.isinf(T_res).any()
        l2_err = float(l2_error(T_res[1:-1, 1:-1, 1:-1], T_exact_span[1:-1, 1:-1, 1:-1]))
        linf_err = float(linf_error(T_res[1:-1, 1:-1, 1:-1], T_exact_span[1:-1, 1:-1, 1:-1]))
        st = "BOUNDED" if (not has_nan and not has_inf and linf_err < 1.0) else "UNBOUNDED"

        print(f"{r_target:<9.2f} | {r_target/cfl_limit:<10.1f}x | {dt_val:<9.4f} | {t_span:<11.2f} | "
              f"{l2_err:<14.4e} | {linf_err:<14.4e} | {st:<10}")

        fixed_steps_results.append({
            'r': r_target,
            'ratio_to_cfl': r_target / cfl_limit,
            'dt': dt_val,
            't_span': t_span,
            'rel_l2': l2_err,
            'linf': linf_err,
            'status': st,
        })

    # Mathematical Von Neumann Amplification Verification
    # For Douglas-Gunn ADI in 3D:
    # xi(a_x, a_y, a_z) = 1 - (a_x + a_y + a_z) / ((1 + a_x/2)(1 + a_y/2)(1 + a_z/2))
    # where a_i = 4 r sin^2(k_i dx / 2) >= 0.
    # At worst-case high-frequency mode (k_i dx = pi): a_i = 4 r.
    print(f"\n--- Part 3: Worst-Case Nyquist Mode Von Neumann Amplification Factor ---")
    print(f"{'Target r':<9} | {'a_x=a_y=a_z':<14} | {'Amplification Factor xi':<25} | {'|xi| <= 1 ?':<12}")
    print("-" * 65)

    nyquist_amplification = []
    for r_target in r_test_list:
        a = 4.0 * r_target
        denom = (1.0 + a / 2.0) ** 3
        xi = 1.0 - (3.0 * a) / denom
        is_stable = bool(abs(xi) <= 1.0)
        print(f"{r_target:<9.2f} | {a:<14.2f} | {xi:<25.6f} | {str(is_stable):<12}")
        nyquist_amplification.append({
            'r': r_target,
            'a_i': a,
            'xi': float(xi),
            'stable': is_stable,
        })

    summary = {
        'fixed_horizon_benchmark': {
            'L': L,
            'N': N,
            'alpha': alpha,
            't_end': t_end,
            'runs': fixed_horizon_results,
        },
        'fixed_steps_benchmark': {
            'num_steps': num_fixed,
            'runs': fixed_steps_results,
        },
        'nyquist_von_neumann_amplification': nyquist_amplification,
        'mathematical_notes': {
            'von_neumann_proof': (
                "For any a_x, a_y, a_z >= 0: prod(1 + a_i/2) >= 1 + 1/2 sum(a_i). "
                "Therefore 2 prod(1 + a_i/2) - sum(a_i) >= 2 > 0, which guarantees "
                "sum(a_i) / prod(1 + a_i/2) < 2. Consequently, xi = 1 - sum(a_i)/prod(1 + a_i/2) "
                "strictly satisfies -1 < xi <= 1 unconditionally for all r > 0 under periodic/Cauchy BCs."
            ),
            'dirichlet_boundary_consistency': (
                "Under homogeneous Dirichlet boundary conditions (T=0 on boundaries), intermediate boundary "
                "values satisfy T* = T** = T^{n+1} = 0 along all domain boundaries. Hence, no boundary "
                "splitting order reduction occurs, retaining O(dt^2 + dx^2) global temporal accuracy."
            )
        },
        'environment': get_environment_metadata(),
    }

    summary_file = os.path.join(output_dir, "stress_benchmark_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved complete Stage 6 stress audit summary to: {summary_file}")
    return summary


if __name__ == '__main__':
    run_stress_benchmark()
