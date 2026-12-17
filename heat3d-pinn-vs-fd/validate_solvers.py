"""
Cross-validation: verify FTCS and ADI against analytical solution.

Uses the "cooling cube" problem (all faces T=0, IC=100) with
t_end=500s (Fo=0.05) so the solution has significant magnitude
and Fourier series converges well.
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from solver_3d.analytical_3d import analytical_cooling_cube_3d
from solver_3d.ftcs_3d import solve_ftcs_3d
from solver_3d.adi_3d import solve_adi_3d
from solver_3d.utils import l2_error, linf_error


def abs_l2(T_num, T_exact):
    """Absolute L2 error (not relative)."""
    return float(np.linalg.norm(T_num.ravel() - T_exact.ravel())
                 / np.sqrt(T_num.size))


def run_validation():
    L = 1.0
    alpha = 1e-4
    T_init = 100.0
    bc = {'x_min':0.0,'x_max':0.0,'y_min':0.0,'y_max':0.0,'z_min':0.0,'z_max':0.0}
    t_end = 500.0

    print("=" * 70)
    print("  SOLVER CROSS-VALIDATION: Cooling Cube")
    print(f"  All faces T=0, IC={T_init}, alpha={alpha}, t_end={t_end}s")
    print(f"  Fourier number: alpha*t/L^2 = {alpha*t_end/L**2:.3f}")
    print("=" * 70)

    N = 20
    x = np.linspace(0, L, N)
    T_exact = analytical_cooling_cube_3d(x, x, x, t_end, alpha, L, T_init, n_terms=30)
    mid = N // 2
    print(f"\nAnalytical: center T={T_exact[mid,mid,mid]:.4f}, "
          f"max={T_exact.max():.4f}")

    print("\nRunning FTCS (r=0.15)...")
    res_ftcs = solve_ftcs_3d(L, N, N, N, t_end, alpha, 0.15, T_init, bc)

    print("Running ADI (r=0.15)...")
    res_adi = solve_adi_3d(L, N, N, N, t_end, alpha, 0.15, T_init, bc)

    s = (slice(1,-1), slice(1,-1), slice(1,-1))
    print(f"\n--- Errors vs Analytical (interior, absolute RMS) ---")
    print(f"  FTCS:     {abs_l2(res_ftcs['T_final'][s], T_exact[s]):.6e}")
    print(f"  ADI:      {abs_l2(res_adi['T_final'][s], T_exact[s]):.6e}")
    print(f"  FTCS-ADI: {abs_l2(res_ftcs['T_final'][s], res_adi['T_final'][s]):.6e}")
    print(f"  FTCS center: {res_ftcs['T_final'][mid,mid,mid]:.4f}")
    print(f"  ADI  center: {res_adi['T_final'][mid,mid,mid]:.4f}")

    print(f"\n--- Wall times ---")
    print(f"  FTCS: {res_ftcs['wall_time']:.2f}s ({res_ftcs['num_steps']} steps)")
    print(f"  ADI:  {res_adi['wall_time']:.2f}s ({res_adi['num_steps']} steps)")

    # ---- BC verification ----
    print("\n--- BC Verification ---")
    face_slices = {
        'x_min': (0, slice(1,-1), slice(1,-1)),
        'x_max': (-1, slice(1,-1), slice(1,-1)),
        'y_min': (slice(1,-1), 0, slice(1,-1)),
        'y_max': (slice(1,-1), -1, slice(1,-1)),
        'z_min': (slice(1,-1), slice(1,-1), 0),
        'z_max': (slice(1,-1), slice(1,-1), -1),
    }
    for nm, T_sol in [("FTCS", res_ftcs['T_final']), ("ADI", res_adi['T_final'])]:
        ok = all(np.allclose(T_sol[sl], 0.0) for _, sl in face_slices.items())
        print(f"  {nm}: {'All BCs PASS' if ok else 'FAIL'}")

    # ---- Convergence study (absolute RMS error) ----
    for solver_name, solver_fn, r_val in [
        ("FTCS", solve_ftcs_3d, 0.15),
        ("ADI",  solve_adi_3d,  0.15),
    ]:
        print(f"\n--- Convergence: {solver_name} vs Analytical (interior abs RMS) ---")
        print(f"  {'N':>5s} | {'dx':>10s} | {'Abs RMS':>12s} | {'Order':>6s}")
        print(f"  {'-'*5} | {'-'*10} | {'-'*12} | {'-'*6}")

        prev_err = prev_dx = None
        for N_t in [10, 20, 40]:
            dx_t = L / (N_t - 1)
            x_t = np.linspace(0, L, N_t)
            T_ex = analytical_cooling_cube_3d(x_t, x_t, x_t, t_end, alpha, L, T_init, n_terms=30)
            res = solver_fn(L, N_t, N_t, N_t, t_end, alpha, r_val, T_init, bc)
            si = (slice(1,-1), slice(1,-1), slice(1,-1))
            err = abs_l2(res['T_final'][si], T_ex[si])
            if prev_err is not None and err > 0:
                order = np.log(prev_err / err) / np.log(prev_dx / dx_t)
                print(f"  {N_t:5d} | {dx_t:10.6f} | {err:12.6e} | {order:6.2f}")
            else:
                print(f"  {N_t:5d} | {dx_t:10.6f} | {err:12.6e} |    -- ")
            prev_err, prev_dx = err, dx_t

    print("\n" + "=" * 70)
    print("  Expected: ~2.0 (O(dx^2) convergence)")
    print("=" * 70)


if __name__ == '__main__':
    run_validation()
