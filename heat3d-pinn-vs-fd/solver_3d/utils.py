"""Shared utilities for the 3D heat conduction solver package."""
import numpy as np
from typing import Tuple, Dict, Union, Callable
import yaml
import os


def load_config(config_path: str = None) -> dict:
    """Load configuration from YAML file.

    Parameters
    ----------
    config_path : str, optional
        Path to YAML config file. If None, loads configs/default.yaml
        relative to the project root.

    Returns
    -------
    dict
        Parsed configuration dictionary.
    """
    if config_path is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(project_root, 'configs', 'default.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_grid(L: float, Nx: int, Ny: int, Nz: int
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Create 1D grid arrays for a cube [0, L]^3.

    Parameters
    ----------
    L : float
        Cube side length.
    Nx, Ny, Nz : int
        Number of grid points per axis (including endpoints).

    Returns
    -------
    x, y, z : np.ndarray
        1D coordinate arrays of shape (Nx,), (Ny,), (Nz,).
    dx, dy, dz : float
        Grid spacings.
    """
    x = np.linspace(0, L, Nx)
    y = np.linspace(0, L, Ny)
    z = np.linspace(0, L, Nz)
    dx = L / (Nx - 1)
    dy = L / (Ny - 1)
    dz = L / (Nz - 1)
    return x, y, z, dx, dy, dz


def compute_fourier_number(alpha: float, dt: float, dx: float) -> float:
    """Compute the mesh Fourier number r = alpha * dt / dx^2."""
    return alpha * dt / dx ** 2


def compute_dt_from_r(r_target: float, alpha: float, dx: float) -> float:
    """Compute time step dt from a target Fourier number.

    Parameters
    ----------
    r_target : float
        Desired Fourier number.
    alpha : float
        Thermal diffusivity.
    dx : float
        Grid spacing.

    Returns
    -------
    float
        Time step dt.
    """
    return r_target * dx ** 2 / alpha


def l2_error(T_numerical: np.ndarray, T_exact: np.ndarray) -> float:
    """Relative L2 error: ||T_num - T_exact||_2 / ||T_exact||_2.

    If T_exact is all zeros, returns the absolute L2 norm instead.
    """
    diff_norm = np.linalg.norm(T_numerical.ravel() - T_exact.ravel())
    exact_norm = np.linalg.norm(T_exact.ravel())
    if exact_norm < 1e-15:
        return diff_norm
    return diff_norm / exact_norm


def linf_error(T_numerical: np.ndarray, T_exact: np.ndarray) -> float:
    """L-infinity (max absolute) error."""
    return float(np.max(np.abs(T_numerical - T_exact)))


def mae_error(T_numerical: np.ndarray, T_exact: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(T_numerical - T_exact)))


def apply_boundary_conditions(T: np.ndarray, bc: Dict[str, float]) -> None:
    """Apply Dirichlet BCs to a 3D temperature array T[ix, iy, iz] in-place.

    Parameters
    ----------
    T : np.ndarray, shape (Nx, Ny, Nz)
        Temperature field (modified in-place).
    bc : dict
        Keys: x_min, x_max, y_min, y_max, z_min, z_max.
    """
    T[0, :, :] = bc['x_min']
    T[-1, :, :] = bc['x_max']
    T[:, 0, :] = bc['y_min']
    T[:, -1, :] = bc['y_max']
    T[:, :, 0] = bc['z_min']
    T[:, :, -1] = bc['z_max']


def initialize_temperature(
    Nx: int, Ny: int, Nz: int,
    T_init: Union[float, np.ndarray, Callable],
    bc: Dict[str, float],
    grid_coords: Tuple[np.ndarray, np.ndarray, np.ndarray] = None
) -> np.ndarray:
    """Create initial temperature field: uniform float, array, or callable with BCs applied.

    Parameters
    ----------
    Nx, Ny, Nz : int
        Grid dimensions.
    T_init : float, np.ndarray, or callable
        Initial temperature specification.
    bc : dict
        Boundary condition values.
    grid_coords : tuple of np.ndarray, optional
        (x, y, z) 1D coordinate arrays required if T_init is callable.

    Returns
    -------
    np.ndarray, shape (Nx, Ny, Nz)
        Initial temperature field.
    """
    if callable(T_init):
        if grid_coords is None:
            raise ValueError("grid_coords (x, y, z) must be provided if T_init is callable")
        x, y, z = grid_coords
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        T = np.array(T_init(X, Y, Z), dtype=np.float64)
    elif isinstance(T_init, np.ndarray):
        T = T_init.copy().astype(np.float64)
    else:
        T = np.full((Nx, Ny, Nz), float(T_init), dtype=np.float64)
    apply_boundary_conditions(T, bc)
    return T


def get_process_rss_mb() -> float:
    """Return process-level Resident Set Size (RSS) in Megabytes.
    
    Uses psutil if available, with fallback to Win32 PSAPI on Windows
    or resource.getrusage on Unix.
    """
    try:
        import psutil
        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        pass

    if os.name == 'nt':
        try:
            import ctypes
            from ctypes import wintypes
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ('cb', wintypes.DWORD),
                    ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t)
                ]
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD
            ]
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            h = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            pass
    else:
        try:
            import resource
            return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        except Exception:
            pass
    return float('nan')


def get_environment_metadata() -> dict:
    """Return comprehensive hardware, OS, and software environment metadata."""
    import sys
    import platform
    import torch

    ram_gb = float('nan')
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024.0**3), 2)
    except Exception:
        pass

    return {
        "python_version": sys.version.split()[0],
        "os": platform.platform(),
        "os_family": platform.system(),
        "architecture": platform.machine(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        "logical_cpu_cores": os.cpu_count(),
        "ram_total_gb": ram_gb,
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_device": "cuda" if torch.cuda.is_available() else "cpu",
        "numpy_precision": "float64",
        "pinn_precision": "float32",
        "torch_num_threads": torch.get_num_threads(),
    }

