"""
3D Analytical Solution for transient heat conduction in a cube.

For the default configuration (y/z faces at T_init), the solution
reduces to a 1D Fourier sine series in x, broadcast to 3D.
"""
import numpy as np
from typing import Dict


def analytical_solution_3d(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    t: float, alpha: float, L: float,
    T_init: float, bc: Dict[str, float],
    n_terms: int = 50
) -> np.ndarray:
    """
    Analytical solution for 3D transient heat conduction on [0,L]^3.

    When y/z boundary temperatures equal T_init, the problem is
    effectively 1D in x: T(x,t) = T_ss(x) + T_transient(x,t).

    Parameters
    ----------
    x : np.ndarray, shape (Nx,)
        x-coordinates.
    y : np.ndarray, shape (Ny,)
        y-coordinates.
    z : np.ndarray, shape (Nz,)
        z-coordinates.
    t : float
        Time instant.
    alpha : float
        Thermal diffusivity (m^2/s).
    L : float
        Domain side length (m).
    T_init : float
        Uniform initial temperature (°C).
    bc : dict
        Boundary conditions: x_min, x_max, y_min, y_max, z_min, z_max.
    n_terms : int
        Number of Fourier series terms.

    Returns
    -------
    T : np.ndarray, shape (Nx, Ny, Nz)
        Temperature field at time t.
    """
    Nx, Ny, Nz = len(x), len(y), len(z)

    # --- t = 0: return IC with BCs ---
    if t == 0:
        T = np.full((Nx, Ny, Nz), T_init, dtype=np.float64)
        _apply_bc(T, bc)
        return T

    T_xmin, T_xmax = bc['x_min'], bc['x_max']

    # Steady-state (linear in x)
    T_ss = T_xmin + (T_xmax - T_xmin) * x / L  # shape (Nx,)

    # Transient part via Fourier sine series
    # phi(x) = T_init - T_ss(x)  is the initial perturbation
    # b_n = (2/L) * integral_0^L phi(x) sin(n pi x / L) dx
    T_transient = np.zeros(Nx, dtype=np.float64)
    for n in range(1, n_terms + 1):
        npi = n * np.pi
        # Analytical Fourier coefficients
        c1 = (T_init - T_xmin) * (1 - np.cos(npi)) / npi
        c2 = -(T_xmax - T_xmin) * (-1) ** (n + 1) / npi
        b_n = 2.0 * (c1 + c2)

        decay = np.exp(-alpha * (npi / L) ** 2 * t)
        T_transient += b_n * np.sin(npi * x / L) * decay

    T_1d = T_ss + T_transient  # shape (Nx,)

    # Broadcast to 3D (solution is constant in y, z for symmetric BCs)
    T = np.empty((Nx, Ny, Nz), dtype=np.float64)
    T[:, :, :] = T_1d[:, np.newaxis, np.newaxis]

    # Enforce BCs explicitly (handles edge/corner consistency)
    _apply_bc(T, bc)
    return T


def _apply_bc(T: np.ndarray, bc: Dict[str, float]) -> None:
    """Apply Dirichlet BCs in-place."""
    T[0, :, :] = bc['x_min']
    T[-1, :, :] = bc['x_max']
    T[:, 0, :] = bc['y_min']
    T[:, -1, :] = bc['y_max']
    T[:, :, 0] = bc['z_min']
    T[:, :, -1] = bc['z_max']


def analytical_cooling_cube_3d(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    t: float, alpha: float, L: float,
    T_init: float, n_terms: int = 20
) -> np.ndarray:
    """
    Analytical solution for a cooling cube: all 6 faces at T=0,
    uniform initial temperature T_init.

    Uses the separable triple Fourier sine series (only odd terms):

        T(x,y,z,t) = sum_{l,m,n odd} C_{lmn}
                      sin(l*pi*x/L) sin(m*pi*y/L) sin(n*pi*z/L)
                      exp(-alpha*pi^2*(l^2+m^2+n^2)*t/L^2)

    where C_{lmn} = (8*T_init) / (pi^3 * l * m * n)

    Parameters
    ----------
    x, y, z : np.ndarray
        1D coordinate arrays.
    t : float
        Time instant.
    alpha : float
        Thermal diffusivity.
    L : float
        Cube side length.
    T_init : float
        Uniform initial temperature.
    n_terms : int
        Number of odd terms per dimension (total terms = n_terms^3).

    Returns
    -------
    T : np.ndarray, shape (Nx, Ny, Nz)
    """
    Nx, Ny, Nz = len(x), len(y), len(z)

    if t == 0:
        T = np.full((Nx, Ny, Nz), T_init, dtype=np.float64)
        T[0, :, :] = 0.0;  T[-1, :, :] = 0.0
        T[:, 0, :] = 0.0;  T[:, -1, :] = 0.0
        T[:, :, 0] = 0.0;  T[:, :, -1] = 0.0
        return T

    T = np.zeros((Nx, Ny, Nz), dtype=np.float64)

    # Pre-compute sin arrays for each odd index
    odd_indices = list(range(1, 2 * n_terms, 2))  # 1, 3, 5, ...
    sin_x = {n: np.sin(n * np.pi * x / L) for n in odd_indices}
    sin_y = {n: np.sin(n * np.pi * y / L) for n in odd_indices}
    sin_z = {n: np.sin(n * np.pi * z / L) for n in odd_indices}

    coeff_base = 64.0 * T_init / (np.pi ** 3)

    for l in odd_indices:
        for m in odd_indices:
            for n in odd_indices:
                C_lmn = coeff_base / (l * m * n)
                decay = np.exp(-alpha * np.pi**2 * (l**2 + m**2 + n**2) * t / L**2)
                if abs(C_lmn * decay) < 1e-15:
                    continue
                # Outer product: sin_x[l] ⊗ sin_y[m] ⊗ sin_z[n]
                T += C_lmn * decay * (
                    sin_x[l][:, np.newaxis, np.newaxis]
                    * sin_y[m][np.newaxis, :, np.newaxis]
                    * sin_z[n][np.newaxis, np.newaxis, :]
                )

    return T


def analytical_single_mode_3d(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    t: float, alpha: float = 1e-4, L: float = 1.0,
    T_amp: float = 1.0
) -> np.ndarray:
    """
    Exact analytical solution for 3D transient heat conduction with single
    harmonic eigenmode initial condition and homogeneous Dirichlet BCs:

        T_exact(x, y, z, t) = T_amp * exp(-3 * pi^2 * alpha * t / L^2)
                             * sin(pi * x / L) * sin(pi * y / L) * sin(pi * z / L)

    Matches Equation (9) of the IEEE Conference Paper specification.
    """
    decay = np.exp(-3.0 * (np.pi ** 2) * alpha * t / (L ** 2))
    sx = np.sin(np.pi * x / L)
    sy = np.sin(np.pi * y / L)
    sz = np.sin(np.pi * z / L)
    return T_amp * decay * (
        sx[:, np.newaxis, np.newaxis]
        * sy[np.newaxis, :, np.newaxis]
        * sz[np.newaxis, np.newaxis, :]
    )


def analytical_multi_mode_3d(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    t: float, alpha: float = 1e-4, L: float = 1.0,
    modes: list = None
) -> np.ndarray:
    """
    Exact analytical solution for 3D transient heat conduction with multi-mode
    harmonic eigenmode initial condition and homogeneous Dirichlet BCs:

        T_exact(x, y, z, t) = sum_{(p,q,r) in S} A_{pqr} exp(-alpha * pi^2 * (p^2+q^2+r^2) * t / L^2)
                             * sin(p * pi * x / L) * sin(q * pi * y / L) * sin(r * pi * z / L)

    Default mode set S:
        (1, 1, 1): A = 1.0  (lambda = 3 * pi^2 * alpha / L^2)
        (2, 1, 1): A = 0.5  (lambda = 6 * pi^2 * alpha / L^2)
        (1, 2, 1): A = 0.5  (lambda = 6 * pi^2 * alpha / L^2)
        (1, 1, 2): A = 0.5  (lambda = 6 * pi^2 * alpha / L^2)

    Parameters
    ----------
    x, y, z : np.ndarray
        1D coordinate arrays.
    t : float
        Time instant.
    alpha : float
        Thermal diffusivity (m^2/s).
    L : float
        Cube side length (m).
    modes : list of tuple, optional
        List of ((p, q, r), A_{pqr}) mode specifications.

    Returns
    -------
    T : np.ndarray, shape (Nx, Ny, Nz)
        Exact multi-mode temperature field at time t.
    """
    if modes is None:
        modes = [
            ((1, 1, 1), 1.0),
            ((2, 1, 1), 0.5),
            ((1, 2, 1), 0.5),
            ((1, 1, 2), 0.5),
        ]

    Nx, Ny, Nz = len(x), len(y), len(z)
    T = np.zeros((Nx, Ny, Nz), dtype=np.float64)

    for (p, q, r), A in modes:
        decay = np.exp(-alpha * (np.pi ** 2) * (p**2 + q**2 + r**2) * t / (L ** 2))
        sx = np.sin(p * np.pi * x / L)
        sy = np.sin(q * np.pi * y / L)
        sz = np.sin(r * np.pi * z / L)
        T += A * decay * (
            sx[:, np.newaxis, np.newaxis]
            * sy[np.newaxis, :, np.newaxis]
            * sz[np.newaxis, np.newaxis, :]
        )

    return T


def analytical_semi_discrete_3d(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    t: float, alpha: float, L: float,
    modes: list = None
) -> np.ndarray:
    """
    Exact semi-discrete solution (continuous in time, discrete in space)
    for 3D transient heat conduction on a uniform grid with Dirichlet BCs.

    Convention:
        The 7-point discrete Laplacian on grid spacing h = dx has exact
        negative eigenvalues for spatial sine modes:
            lambda_h^{(p,q,r)} = - (4 / h^2) * [
                sin^2(p * pi * h / (2 * L)) +
                sin^2(q * pi * h / (2 * L)) +
                sin^2(r * pi * h / (2 * L))
            ]
        and the exact ODE system dT_h/dt = alpha * Delta_h T_h has solution:
            T_semi(x, y, z, t) = sum_{(p,q,r) in S} A_{pqr} exp(alpha * lambda_h^{(p,q,r)} * t)
                                 * sin(p * pi * x / L) * sin(q * pi * y / L) * sin(r * pi * z / L)

    Comparing numerical solvers against T_semi isolates pure temporal discretization
    error from spatial discretization error.

    Parameters
    ----------
    x, y, z : np.ndarray
        1D coordinate arrays (must be uniform, dx = dy = dz = h).
    t : float
        Time instant (s).
    alpha : float
        Thermal diffusivity (m^2/s).
    L : float
        Domain side length (m).
    modes : list of tuple, optional
        List of ((p, q, r), A_{pqr}). If None, defaults to Problem A single mode ((1,1,1), 1.0).

    Returns
    -------
    T : np.ndarray, shape (Nx, Ny, Nz)
        Exact semi-discrete temperature field at time t.
    """
    if modes is None:
        modes = [((1, 1, 1), 1.0)]

    Nx, Ny, Nz = len(x), len(y), len(z)
    dx = x[1] - x[0]
    h = dx

    T = np.zeros((Nx, Ny, Nz), dtype=np.float64)

    for (p, q, r), A in modes:
        # Exact discrete Laplacian eigenvalue (strictly negative)
        lam_h = - (4.0 / (h ** 2)) * (
            (np.sin(p * np.pi * h / (2.0 * L))) ** 2 +
            (np.sin(q * np.pi * h / (2.0 * L))) ** 2 +
            (np.sin(r * np.pi * h / (2.0 * L))) ** 2
        )
        decay = np.exp(alpha * lam_h * t)
        sx = np.sin(p * np.pi * x / L)
        sy = np.sin(q * np.pi * y / L)
        sz = np.sin(r * np.pi * z / L)
        T += A * decay * (
            sx[:, np.newaxis, np.newaxis]
            * sy[np.newaxis, :, np.newaxis]
            * sz[np.newaxis, np.newaxis, :]
        )

    return T


def gaussian_exact_series_3d(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    t: float, alpha: float, L: float = 1.0,
    T_max: float = 100.0,
    center: tuple = (0.5, 0.5, 0.5),
    sigma: float = 0.1,
    n_modes: int = 40,
    n_quad: int = 200
) -> np.ndarray:
    """
    Exact continuous Fourier sine series solution for a 3D Gaussian heat packet
    subject to homogeneous Dirichlet boundary conditions on [0, L]^3:

        T_0(x, y, z) = T_max * exp(-[(x-x0)^2 + (y-y0)^2 + (z-z0)^2] / (2 * sigma^2))

    Because the Gaussian factors as g(x)*g(y)*g(z), the 3D Fourier coefficients
    factor as B_{pqr} = T_max * b_p * b_q * b_r, where b_p is computed via
    high-order Gauss-Legendre quadrature.

    Parameters
    ----------
    x, y, z : np.ndarray
        1D coordinate arrays.
    t : float
        Time instant (s).
    alpha : float
        Thermal diffusivity (m^2/s).
    L : float
        Domain size.
    T_max : float
        Peak initial temperature (°C).
    center : tuple of float
        (x0, y0, z0) center coordinates.
    sigma : float
        Gaussian standard deviation width.
    n_modes : int
        Number of sine modes in each direction (K).
    n_quad : int
        Number of Gauss-Legendre quadrature nodes for computing 1D coefficients.

    Returns
    -------
    T : np.ndarray, shape (Nx, Ny, Nz)
        Exact continuous temperature field.
    """
    x0, y0, z0 = center
    Nx, Ny, Nz = len(x), len(y), len(z)

    # Precompute 1D Fourier sine coefficients via Gauss-Legendre quadrature
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    # Map [-1, 1] to [0, L]
    xq = 0.5 * L * (nodes + 1.0)
    wq = 0.5 * L * weights

    def get_1d_coeffs(coord0):
        g = np.exp(- (xq - coord0)**2 / (2.0 * sigma**2))
        c = np.zeros(n_modes, dtype=np.float64)
        for p in range(1, n_modes + 1):
            s = np.sin(p * np.pi * xq / L)
            c[p - 1] = (2.0 / L) * np.sum(wq * g * s)
        return c

    bx = get_1d_coeffs(x0)
    by = get_1d_coeffs(y0)
    bz = get_1d_coeffs(z0)

    # Modal decay factors
    p_vec = np.arange(1, n_modes + 1)
    decay_x = np.exp(-alpha * (np.pi ** 2) * (p_vec ** 2) * t / (L ** 2))
    decay_y = np.exp(-alpha * (np.pi ** 2) * (p_vec ** 2) * t / (L ** 2))
    decay_z = np.exp(-alpha * (np.pi ** 2) * (p_vec ** 2) * t / (L ** 2))

    # Evaluate 1D sums at target grid coordinates
    # F_x(x) = sum_p b_p * decay_x_p * sin(p * pi * x / L)
    p_arr = p_vec[None, :]  # shape (1, n_modes)
    sin_x = np.sin(np.pi * x[:, None] * p_arr / L)  # (Nx, n_modes)
    sin_y = np.sin(np.pi * y[:, None] * p_arr / L)  # (Ny, n_modes)
    sin_z = np.sin(np.pi * z[:, None] * p_arr / L)  # (Nz, n_modes)

    fx = sin_x @ (bx * decay_x)  # shape (Nx,)
    fy = sin_y @ (by * decay_y)  # shape (Ny,)
    fz = sin_z @ (bz * decay_z)  # shape (Nz,)

    T = T_max * (fx[:, None, None] * fy[None, :, None] * fz[None, None, :])
    # Enforce exact Dirichlet BCs on boundary nodes
    T[0, :, :] = 0.0
    T[-1, :, :] = 0.0
    T[:, 0, :] = 0.0
    T[:, -1, :] = 0.0
    T[:, :, 0] = 0.0
    T[:, :, -1] = 0.0

    return T


def gaussian_semi_discrete_3d(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    t: float, alpha: float, L: float = 1.0,
    T_max: float = 100.0,
    center: tuple = (0.5, 0.5, 0.5),
    sigma: float = 0.1
) -> np.ndarray:
    """
    Exact semi-discrete solution (discrete in space, continuous in time)
    for 3D Gaussian heat packet using 3D Discrete Sine Transform (DST Type 1).

    Parameters
    ----------
    x, y, z : np.ndarray
        1D coordinate arrays on [0, L] with dx = dy = dz = h.
    t : float
        Time instant (s).
    alpha : float
        Thermal diffusivity (m^2/s).
    L : float
        Domain side length.
    T_max : float
        Peak temperature.
    center : tuple
        (x0, y0, z0).
    sigma : float
        Gaussian standard deviation width.

    Returns
    -------
    T : np.ndarray, shape (Nx, Ny, Nz)
        Exact semi-discrete temperature field.
    """
    from scipy.fft import dstn, idstn

    Nx, Ny, Nz = len(x), len(y), len(z)
    dx = x[1] - x[0]
    h = dx
    mx, my, mz = Nx - 2, Ny - 2, Nz - 2

    # Grid of interior nodes
    X, Y, Z = np.meshgrid(x[1:-1], y[1:-1], z[1:-1], indexing='ij')
    x0, y0, z0 = center
    u0_interior = T_max * np.exp(-((X - x0)**2 + (Y - y0)**2 + (Z - z0)**2) / (2.0 * sigma**2))

    # 3D DST Type 1
    u0_hat = dstn(u0_interior, type=1)

    # 3D discrete Laplacian eigenvalues
    p = np.arange(1, mx + 1)[:, None, None]
    q = np.arange(1, my + 1)[None, :, None]
    r = np.arange(1, mz + 1)[None, None, :]

    lam_h = - (4.0 / (h ** 2)) * (
        (np.sin(p * np.pi * h / (2.0 * L))) ** 2 +
        (np.sin(q * np.pi * h / (2.0 * L))) ** 2 +
        (np.sin(r * np.pi * h / (2.0 * L))) ** 2
    )

    decay = np.exp(alpha * lam_h * t)
    u_t_hat = u0_hat * decay
    u_t_interior = idstn(u_t_hat, type=1)

    T = np.zeros((Nx, Ny, Nz), dtype=np.float64)
    T[1:-1, 1:-1, 1:-1] = u_t_interior
    return T



# ------------------------------------------------------------------ #
if __name__ == '__main__':
    x = np.linspace(0, 1, 20)
    y = np.linspace(0, 1, 20)
    z = np.linspace(0, 1, 20)
    alpha = 1e-4
    L = 1.0
    T_init = 50.0
    bc = {
        'x_min': 100.0, 'x_max': 0.0,
        'y_min': 50.0, 'y_max': 50.0,
        'z_min': 50.0, 'z_max': 50.0
    }

    print("Analytical solution self-test:")
    for t_val in [0.0, 100.0, 1000.0, 10000.0]:
        T = analytical_solution_3d(x, y, z, t_val, alpha, L, T_init, bc)
        interior = T[1:-1, 1:-1, 1:-1]
        print(f"  t={t_val:8.1f}s | Min: {T.min():7.2f} | Max: {T.max():7.2f} "
              f"| Mean(interior): {interior.mean():7.2f}")

    # Steady-state check: at t -> inf, T_ss = 100*(1-x/L)
    T_ss = analytical_solution_3d(x, y, z, 1e8, alpha, L, T_init, bc)
    T_expected = 100.0 * (1 - x / L)
    mid_slice = T_ss[:, 10, 10]
    err = np.max(np.abs(mid_slice - T_expected))
    print(f"\n  Steady-state max error (mid y-z slice): {err:.2e}")
