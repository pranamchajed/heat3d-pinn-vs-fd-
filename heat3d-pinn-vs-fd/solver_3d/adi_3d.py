"""
3D Alternating Direction Implicit (ADI) solver — Douglas-Gunn splitting.

    dT/dt = alpha * (d²T/dx² + d²T/dy² + d²T/dz²)

Stability and Boundedness:
- Unconditional stability (|G| <= 1 for all r > 0) is established by
  von Neumann (Fourier-mode) analysis under periodic or Cauchy (unbounded) domain
  assumptions where directional difference operators commute.
- For finite Cartesian domains with Dirichlet boundary conditions,
  physical boundary values are enforced on intermediate fractional stages,
  yielding empirically bounded solutions across large Fourier numbers (r >> 1/6).
- Accuracy remains governed by truncation error O(dt² + dx²); very large time steps
  preserve boundedness but increase temporal discretization error.
See TECHNICAL_VALIDATION_REPORT.md §4.3 for mathematical analysis and benchmarks.

Uses scipy.linalg.solve_banded for efficient tridiagonal solves.
"""
import time
import numpy as np
from typing import Dict, Union, Callable
from scipy.linalg import solve_banded

from solver_3d.utils import (
    create_grid,
    compute_dt_from_r,
    compute_fourier_number,
    initialize_temperature,
    apply_boundary_conditions,
)


def _build_tridiag_banded(r: float, M: int, theta: float = 0.5) -> np.ndarray:
    """Build banded matrix (3, M) for the implicit operator (I - theta * r δ²).

    The tridiagonal system has:
        main diagonal:  1 + 2 * theta * r
        off-diagonals:  -theta * r
    """
    ab = np.zeros((3, M), dtype=np.float64)
    ab[0, 1:] = -theta * r        # upper diagonal
    ab[1, :] = 1.0 + 2.0 * theta * r  # main diagonal
    ab[2, :-1] = -theta * r        # lower diagonal
    return ab


def solve_adi_3d(
    L: float, Nx: int, Ny: int, Nz: int,
    t_end: float, alpha: float, r_target: float,
    T_init: Union[float, np.ndarray, Callable], bc: Dict[str, float],
    return_history: bool = False,
    history_interval: int = 100,
) -> dict:
    """
    Solve 3D transient heat conduction using Douglas-Gunn ADI (theta=0.5).

    Parameters
    ----------
    L : float
        Domain size (cube side length).
    Nx, Ny, Nz : int
        Number of grid points per direction.
    t_end : float
        End time (s).
    alpha : float
        Thermal diffusivity (m^2/s).
    r_target : float
        Target Fourier number. Can exceed explicit CFL limit (1/6); unconditionally
        stable under periodic/unbounded von Neumann assumptions, and empirically
        bounded under the implemented Dirichlet boundary enforcement.
    T_init : float, np.ndarray, or Callable
        Initial temperature (°C).
    bc : dict
        Boundary conditions {x_min, x_max, y_min, y_max, z_min, z_max}.
    return_history : bool
        Store snapshots at regular intervals.
    history_interval : int
        Snapshot every this many steps.

    Returns
    -------
    dict  (same keys as solve_ftcs_3d)
    """
    # --- Grid ---
    x, y, z, dx, dy, dz = create_grid(L, Nx, Ny, Nz)
    assert np.isclose(dx, dy) and np.isclose(dx, dz), \
        "ADI implementation requires uniform grid (dx = dy = dz)."

    # --- Time stepping ---
    dt = compute_dt_from_r(r_target, alpha, dx)
    num_steps = int(np.ceil(t_end / dt))
    dt = t_end / num_steps
    r = compute_fourier_number(alpha, dt, dx)
    theta = 0.5

    print(f"ADI 3D: N={Nx}, dt={dt:.6e}, r={r:.6f}, steps={num_steps}")

    # Interior sizes
    mx = Nx - 2  # interior nodes in x
    my = Ny - 2
    mz = Nz - 2

    # Pre-build tridiagonal banded matrices (same for all 3 sweeps)
    ab_x = _build_tridiag_banded(r, mx, theta=theta)
    ab_y = _build_tridiag_banded(r, my, theta=theta)
    ab_z = _build_tridiag_banded(r, mz, theta=theta)

    # --- Initialise ---
    T = initialize_temperature(Nx, Ny, Nz, T_init, bc, grid_coords=(x, y, z))

    history = []
    history_times = []
    if return_history:
        history.append(T.copy())
        history_times.append(0.0)

    # --- Discrete Laplacian helper (returns interior only) ---
    def lap_x(A):
        return A[2:, 1:-1, 1:-1] - 2*A[1:-1, 1:-1, 1:-1] + A[:-2, 1:-1, 1:-1]

    def lap_y(A):
        return A[1:-1, 2:, 1:-1] - 2*A[1:-1, 1:-1, 1:-1] + A[1:-1, :-2, 1:-1]

    def lap_z(A):
        return A[1:-1, 1:-1, 2:] - 2*A[1:-1, 1:-1, 1:-1] + A[1:-1, 1:-1, :-2]

    # --- Main loop ---
    wall_start = time.perf_counter()

    T_star = np.empty_like(T)   # after x-sweep
    T_dstar = np.empty_like(T)  # after y-sweep
    T_new = np.empty_like(T)

    for step in range(1, num_steps + 1):
        Tn = T.copy()

        Lx = lap_x(Tn)
        Ly = lap_y(Tn)
        Lz = lap_z(Tn)

        # Step 1: (I - theta*r δ²_x) T* = [I + (1-theta)*r δ²_x + r δ²_y + r δ²_z] T^n
        rhs_interior = Tn[1:-1, 1:-1, 1:-1] + (1.0 - theta) * r * Lx + r * Ly + r * Lz

        # ====== Step 1: x-sweep (vectorized multi-RHS) ======
        T_star[:] = Tn  # copy boundaries
        rhs_mat = rhs_interior.reshape(mx, my * mz).copy()
        rhs_mat[0, :] += theta * r * bc['x_min']
        rhs_mat[-1, :] += theta * r * bc['x_max']
        T_star[1:-1, 1:-1, 1:-1] = solve_banded((1, 1), ab_x, rhs_mat).reshape(mx, my, mz)

        # ====== Step 2: y-sweep (vectorized multi-RHS) ======
        # (I - theta*r δ²_y) T** = T* - theta*r δ²_y T^n
        rhs_step2 = T_star[1:-1, 1:-1, 1:-1] - theta * r * Ly
        T_dstar[:] = Tn  # copy boundaries
        rhs_y = rhs_step2.transpose(1, 0, 2).reshape(my, mx * mz).copy()
        rhs_y[0, :] += theta * r * bc['y_min']
        rhs_y[-1, :] += theta * r * bc['y_max']
        T_dstar[1:-1, 1:-1, 1:-1] = solve_banded((1, 1), ab_y, rhs_y).reshape(my, mx, mz).transpose(1, 0, 2)

        # ====== Step 3: z-sweep (vectorized multi-RHS) ======
        # (I - theta*r δ²_z) T^{n+1} = T** - theta*r δ²_z T^n
        rhs_step3 = T_dstar[1:-1, 1:-1, 1:-1] - theta * r * Lz
        T_new[:] = Tn  # copy boundaries
        rhs_z = rhs_step3.transpose(2, 0, 1).reshape(mz, mx * my).copy()
        rhs_z[0, :] += theta * r * bc['z_min']
        rhs_z[-1, :] += theta * r * bc['z_max']
        T_new[1:-1, 1:-1, 1:-1] = solve_banded((1, 1), ab_z, rhs_z).reshape(mz, mx, my).transpose(1, 2, 0)

        apply_boundary_conditions(T_new, bc)
        T[:] = T_new

        if return_history and step % history_interval == 0:
            history.append(T.copy())
            history_times.append(step * dt)

    if return_history and (num_steps % history_interval != 0):
        history.append(T.copy())
        history_times.append(num_steps * dt)

    wall_time = time.perf_counter() - wall_start

    result = {
        'T_final': T,
        'x': x, 'y': y, 'z': z,
        'num_steps': num_steps,
        'dt': dt,
        'r': r,
        'wall_time': wall_time,
    }
    if return_history:
        result['history'] = np.array(history)
        result['history_times'] = np.array(history_times)

    return result


# ------------------------------------------------------------------ #
if __name__ == '__main__':
    L = 1.0
    Nx = Ny = Nz = 20
    t_end = 100.0
    alpha = 1e-4
    T_init = 50.0
    bc = {
        'x_min': 100.0, 'x_max': 0.0,
        'y_min': 50.0, 'y_max': 50.0,
        'z_min': 50.0, 'z_max': 50.0,
    }

    # Test with multiple Fourier numbers (evaluating empirical boundedness across small and large r)
    for r_val in [0.15, 0.4, 2.0]:
        print(f"\n{'='*50}")
        print(f"Testing ADI with r_target = {r_val}")
        res = solve_adi_3d(L, Nx, Ny, Nz, t_end, alpha, r_val, T_init, bc)
        T = res['T_final']
        print(f"  Min:  {T.min():.4f}")
        print(f"  Max:  {T.max():.4f}")
        print(f"  Mean: {T.mean():.4f}")
        print(f"  Wall time: {res['wall_time']:.4f}s, Steps: {res['num_steps']}")
