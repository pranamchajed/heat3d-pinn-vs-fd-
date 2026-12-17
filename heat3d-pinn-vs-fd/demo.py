"""
Quickstart Demo: 3D Transient Heat Conduction Solver Suite
==========================================================
Runs a fast head-to-head comparison among:
  1. Exact Closed-Form Analytical Reference
  2. Explicit Finite-Difference Method (FTCS)
  3. Douglas-Gunn Alternating Direction Implicit (ADI)
  4. Physics-Informed Neural Network (PINN)

Executes in ~2 seconds, prints a formatted metrics table,
and saves a 4-panel mid-plane visual contour plot to outputs/demo_comparison.png.
"""
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import torch

# Ensure project root is in path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from solver_3d.utils import create_grid, l2_error, linf_error, mae_error
from solver_3d.analytical_3d import analytical_single_mode_3d
from solver_3d.ftcs_3d import solve_ftcs_3d
from solver_3d.adi_3d import solve_adi_3d
from pinn.model import HeatPINN
from pinn.evaluate import evaluate_pinn_grid


def main():
    print("=" * 80)
    print("  3D TRANSIENT HEAT CONDUCTION — QUICKSTART DEMO")
    print("=" * 80)

    # 1. Physical and Domain Setup
    L = 1.0           # Unit cube side length (m)
    N = 20            # Grid points per dimension (20x20x20 = 8,000 nodes)
    alpha = 1.0e-4    # Thermal diffusivity (m^2/s)
    t_eval = 100.0    # Simulation time (s)
    bc = {'x_min': 0.0, 'x_max': 0.0, 'y_min': 0.0, 'y_max': 0.0, 'z_min': 0.0, 'z_max': 0.0}

    print(f"Domain: Unit Cube [0, {L}]^3 | Grid: {N}x{N}x{N} ({N**3:,} nodes)")
    print(f"Diffusivity alpha: {alpha} m^2/s | Target Time t: {t_eval} s")
    print("-" * 80)

    # 2. Exact Analytical Ground Truth
    x, y, z, dx, dy, dz = create_grid(L, N, N, N)
    t0 = time.perf_counter()
    T_exact = analytical_single_mode_3d(x, y, z, t_eval, alpha, L)
    time_exact = time.perf_counter() - t0

    # 3. Initial Condition (Single Harmonic Mode)
    ic_func = lambda X, Y, Z: np.sin(np.pi * X / L) * np.sin(np.pi * Y / L) * np.sin(np.pi * Z / L)

    # 4. Explicit FTCS Solver
    print("-> Running Explicit FTCS (r = 0.15)...")
    res_ftcs = solve_ftcs_3d(L, N, N, N, t_eval, alpha, r_target=0.15, T_init=ic_func, bc=bc)
    T_ftcs = res_ftcs['T_final']
    time_ftcs = res_ftcs['wall_time']

    # 5. Douglas-Gunn ADI Solver
    print("-> Running Douglas-Gunn ADI (implicit scheme, r = 0.40)...")
    res_adi = solve_adi_3d(L, N, N, N, t_eval, alpha, r_target=0.40, T_init=ic_func, bc=bc)
    T_adi = res_adi['T_final']
    time_adi = res_adi['wall_time']

    # 5. Physics-Informed Neural Network (PINN) Inference
    pinn_ckpt = os.path.join(project_root, 'outputs', 'benchmark', 'model_final.pt')
    T_pinn = None
    time_pinn = 0.0
    if os.path.exists(pinn_ckpt):
        print("-> Running PINN Forward Inference...")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        state = torch.load(pinn_ckpt, map_location=device, weights_only=False)
        
        layers = 4
        units = 64
        if isinstance(state, dict) and 'config' in state and 'pinn' in state['config']:
            pinn_cfg = state['config']['pinn']
            layers = pinn_cfg.get('hidden_layers', 4)
            units = pinn_cfg.get('hidden_units', 64)
            
        model = HeatPINN(hidden_layers=layers, hidden_units=units).to(device)
        model.load_state_dict(state['model_state_dict'] if isinstance(state, dict) and 'model_state_dict' in state else state)
        model.eval()

        t0 = time.perf_counter()
        # Evaluate PINN at t_eval (normalized with respect to benchmark t_end=500)
        t_norm = t_eval / 500.0
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel(), np.full(X.size, t_norm)], axis=1)
        with torch.no_grad():
            preds = model(torch.tensor(pts, dtype=torch.float32, device=device)).cpu().numpy()
        T_pinn = preds.reshape((N, N, N))
        time_pinn = time.perf_counter() - t0
    else:
        print("   (Note: PINN checkpoint not found, skipping neural inference)")

    # 6. Error Quantification (Interior Nodes)
    s = (slice(1, -1), slice(1, -1), slice(1, -1))
    mid = N // 2

    err_ftcs_l2 = l2_error(T_ftcs[s], T_exact[s])
    err_ftcs_max = linf_error(T_ftcs[s], T_exact[s])

    err_adi_l2 = l2_error(T_adi[s], T_exact[s])
    err_adi_max = linf_error(T_adi[s], T_exact[s])

    # 7. Print Formatted Results Table
    print("\n" + "=" * 80)
    print("  DEMO BENCHMARK RESULTS SUMMARY (t = 100 s, N = 20)")
    print("=" * 80)
    print(f"{'Method':<20} | {'Runtime (s)':<12} | {'Rel L2 Error':<14} | {'Max Error (°C)':<14} | {'Center T (°C)':<12}")
    print("-" * 80)
    print(f"{'Analytical (Exact)':<20} | {time_exact:<12.5f} | {'0.0000%':<14} | {'0.0000e+00':<14} | {T_exact[mid,mid,mid]:<12.6f}")
    print(f"{'FTCS (Explicit)':<20} | {time_ftcs:<12.4f} | {err_ftcs_l2*100:<13.4f}% | {err_ftcs_max:<14.4e} | {T_ftcs[mid,mid,mid]:<12.6f}")
    print(f"{'Douglas-Gunn ADI':<20} | {time_adi:<12.4f} | {err_adi_l2*100:<13.4f}% | {err_adi_max:<14.4e} | {T_adi[mid,mid,mid]:<12.6f}")
    if T_pinn is not None:
        err_pinn_l2 = l2_error(T_pinn[s], T_exact[s])
        err_pinn_max = linf_error(T_pinn[s], T_exact[s])
        print(f"{'PINN (Neural)':<20} | {time_pinn:<12.4f} | {err_pinn_l2*100:<13.4f}% | {err_pinn_max:<14.4e} | {T_pinn[mid,mid,mid]:<12.6f}")
    print("=" * 80)

    # 8. Generate Visual Contour Comparison
    print("\n-> Generating visual comparison plot...")
    fig, axes = plt.subplots(1, 4 if T_pinn is not None else 3, figsize=(16 if T_pinn is not None else 12, 3.8), constrained_layout=True)

    k_mid = N // 2
    vmin, vmax = 0.0, 1.0

    im0 = axes[0].imshow(T_exact[:, :, k_mid].T, origin='lower', extent=[0, 1, 0, 1], cmap='hot', vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Exact Analytical\n(Center: {T_exact[mid,mid,k_mid]:.4f} °C)", fontweight='bold')
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")

    im1 = axes[1].imshow(T_ftcs[:, :, k_mid].T, origin='lower', extent=[0, 1, 0, 1], cmap='hot', vmin=vmin, vmax=vmax)
    axes[1].set_title(f"FTCS (Explicit)\n(Rel L2: {err_ftcs_l2*100:.2f}%)", fontweight='bold')
    axes[1].set_xlabel("x (m)")

    im2 = axes[2].imshow(T_adi[:, :, k_mid].T, origin='lower', extent=[0, 1, 0, 1], cmap='hot', vmin=vmin, vmax=vmax)
    axes[2].set_title(f"Douglas-Gunn ADI\n(Rel L2: {err_adi_l2*100:.2f}%)", fontweight='bold')
    axes[2].set_xlabel("x (m)")

    if T_pinn is not None:
        im3 = axes[3].imshow(T_pinn[:, :, k_mid].T, origin='lower', extent=[0, 1, 0, 1], cmap='hot', vmin=vmin, vmax=vmax)
        axes[3].set_title(f"PINN (Neural)\n(Rel L2: {err_pinn_l2*100:.2f}%)", fontweight='bold')
        axes[3].set_xlabel("x (m)")
        fig.colorbar(im3, ax=axes, fraction=0.015, pad=0.03, label="Temperature (°C)")
    else:
        fig.colorbar(im2, ax=axes, fraction=0.015, pad=0.03, label="Temperature (°C)")

    out_fig = os.path.join(project_root, 'outputs', 'demo_comparison.png')
    os.makedirs(os.path.dirname(out_fig), exist_ok=True)
    plt.savefig(out_fig, dpi=150)
    plt.close()

    print(f"-> Visual contour plot saved to: {out_fig}")
    print("\nDemo completed successfully! To reproduce full benchmark studies, run: python main.py --all\n")


if __name__ == '__main__':
    main()
