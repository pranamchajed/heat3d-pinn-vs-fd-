"""
3D Forward-Time Central-Space (FTCS) explicit finite difference solver
for the transient heat equation:

    dT/dt = alpha * (d²T/dx² + d²T/dy² + d²T/dz²)

Stability constraint: r = alpha*dt/dx² <= 1/6 for 3D.
Fully vectorized — no Python loops over spatial indices.
"""
import time
import warnings
import numpy as np
from typing import Dict, Union, Callable

from solver_3d.utils import (
    create_grid,
    compute_dt_from_r,
    compute_fourier_number,
    initialize_temperature,
    apply_boundary_conditions,
)


def solve_ftcs_3d(
    L: float, Nx: int, Ny: int, Nz: int,
    t_end: float, alpha: float, r_target: float,
    T_init: Union[float, np.ndarray, Callable], bc: Dict[str, float],
    return_history: bool = False,
    history_interval: int = 100,
) -> dict:
    """
    Solve 3D transient heat conduction using FTCS (explicit) scheme.

    Parameters
    ----------
    L : float
        Domain size (cube side length).
    Nx, Ny, Nz : int
        Number of grid points in each direction.
    t_end : float
        End time (s).
    alpha : float
        Thermal diffusivity (m^2/s).
    r_target : float
        Target Fourier number (must be <= 1/6 for stability).
    T_init : float
        Uniform initial temperature (°C).
    bc : dict
        Boundary conditions {x_min, x_max, y_min, y_max, z_min, z_max}.
    return_history : bool
        If True, store snapshots at regular intervals.
    history_interval : int
        Store a snapshot every this many time steps.

    Returns
    -------
    result : dict
        'T_final'       : np.ndarray (Nx, Ny, Nz)
        'x', 'y', 'z'   : 1D grid arrays
        'num_steps'      : int
        'dt'             : float
        'r'              : float — actual Fourier number
        'wall_time'      : float — seconds
        'history'        : np.ndarray — if return_history
        'history_times'  : np.ndarray — if return_history
    """
    # --- Stability check ---
    if r_target > 1.0 / 6.0:
        warnings.warn(
            f"r_target={r_target:.4f} > 1/6 = {1/6:.4f}. "
            "3D FTCS will be UNSTABLE!", stacklevel=2
        )

    # --- Grid ---
    x, y, z, dx, dy, dz = create_grid(L, Nx, Ny, Nz)
    assert np.isclose(dx, dy) and np.isclose(dx, dz), \
        "FTCS implementation requires uniform grid (dx = dy = dz)."

    # --- Time stepping ---
    dt = compute_dt_from_r(r_target, alpha, dx)
    num_steps = int(np.ceil(t_end / dt))
    dt = t_end / num_steps  # adjust so we land exactly on t_end
    r = compute_fourier_number(alpha, dt, dx)

    print(f"FTCS 3D: N={Nx}, dt={dt:.6e}, r={r:.6f}, steps={num_steps}")

    # --- Initialise ---
    T = initialize_temperature(Nx, Ny, Nz, T_init, bc, grid_coords=(x, y, z))
    T_new = T.copy()

    history = []
    history_times = []
    if return_history:
        history.append(T.copy())
        history_times.append(0.0)

    # --- Main loop ---
    wall_start = time.perf_counter()
    for step in range(1, num_steps + 1):
        # Vectorised FTCS update on interior nodes
        T_new[1:-1, 1:-1, 1:-1] = T[1:-1, 1:-1, 1:-1] + r * (
            T[2:,   1:-1, 1:-1] + T[:-2, 1:-1, 1:-1]   # x-neighbours
          + T[1:-1, 2:,   1:-1] + T[1:-1, :-2, 1:-1]    # y-neighbours
          + T[1:-1, 1:-1, 2:]   + T[1:-1, 1:-1, :-2]    # z-neighbours
          - 6.0 * T[1:-1, 1:-1, 1:-1]
        )

        apply_boundary_conditions(T_new, bc)
        T[:] = T_new

        if return_history and step % history_interval == 0:
            history.append(T.copy())
            history_times.append(step * dt)

    # Ensure final snapshot is captured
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
    r_target = 0.15
    T_init = 50.0
    bc = {
        'x_min': 100.0, 'x_max': 0.0,
        'y_min': 50.0, 'y_max': 50.0,
        'z_min': 50.0, 'z_max': 50.0,
    }

    print("--- 3D FTCS Heat Conduction Solver ---")
    res = solve_ftcs_3d(L, Nx, Ny, Nz, t_end, alpha, r_target, T_init, bc)
    T = res['T_final']

    print(f"\nResults at t={t_end}s:")
    print(f"  Min:  {T.min():.4f}")
    print(f"  Max:  {T.max():.4f}")
    print(f"  Mean: {T.mean():.4f}")
    print(f"  Wall time: {res['wall_time']:.4f}s")
    print(f"  Steps: {res['num_steps']}")

    # Verify BCs
    print("\nBC verification:")
    for name, slc in [('x_min', T[0,:,:]),  ('x_max', T[-1,:,:]),
                      ('y_min', T[:,0,:]),  ('y_max', T[:,-1,:]),
                      ('z_min', T[:,:,0]),  ('z_max', T[:,:,-1])]:
        ok = np.allclose(slc, bc[name])
        print(f"  {name} = {bc[name]}: {'PASS' if ok else 'FAIL'}")
