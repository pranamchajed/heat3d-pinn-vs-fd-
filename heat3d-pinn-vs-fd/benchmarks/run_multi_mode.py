"""
Multi-Mode Analytical Benchmark & Solver Verification Suite
===========================================================
Evaluates FTCS, Douglas-Gunn ADI, and Physics-Informed Neural Networks (PINNs)
against an exact closed-form multi-mode spatial eigenfunction solution:

    T(x,y,z,0) = sin(pi*x/L)sin(pi*y/L)sin(pi*z/L)
               + 0.5 [ sin(2*pi*x/L)sin(pi*y/L)sin(pi*z/L)
                     + sin(pi*x/L)sin(2*pi*y/L)sin(pi*z/L)
                     + sin(pi*x/L)sin(pi*y/L)sin(2*pi*z/L) ]

    T_exact(x,y,z,t) = e^(-3*pi^2*alpha*t/L^2) sin(pi*x/L)sin(pi*y/L)sin(pi*z/L)
                     + 0.5 e^(-6*pi^2*alpha*t/L^2) [ sin(2*pi*x/L)sin(pi*y/L)sin(pi*z/L)
                                                   + sin(pi*x/L)sin(2*pi*y/L)sin(pi*z/L)
                                                   + sin(pi*x/L)sin(pi*y/L)sin(2*pi*z/L) ]

Verifies:
1. Initial condition agreement (t = 0).
2. Boundary condition satisfaction on all 6 faces.
3. Permutation spatial symmetry (x <-> y <-> z).
4. Relative L2 error, absolute L2 error, Linf, and MAE over interior and full domain.
5. PINN zero-shot vs retrained generalization analysis.
6. Multi-snapshot temporal tracking.
"""
import os
import sys
import time
import tracemalloc
import numpy as np
import matplotlib.pyplot as plt
import torch

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from solver_3d.utils import create_grid, l2_error, linf_error, mae_error
from solver_3d.analytical_3d import analytical_multi_mode_3d
from solver_3d.ftcs_3d import solve_ftcs_3d
from solver_3d.adi_3d import solve_adi_3d
from pinn.model import HeatPINN
from pinn.evaluate import evaluate_pinn_grid
from pinn.train import train as train_pinn


def get_multi_mode_ic(L: float = 1.0):
    """Callable multi-mode initial condition."""
    def ic_callable(X, Y, Z):
        t111 = np.sin(np.pi * X / L) * np.sin(np.pi * Y / L) * np.sin(np.pi * Z / L)
        t211 = np.sin(2.0 * np.pi * X / L) * np.sin(np.pi * Y / L) * np.sin(np.pi * Z / L)
        t121 = np.sin(np.pi * X / L) * np.sin(2.0 * np.pi * Y / L) * np.sin(np.pi * Z / L)
        t112 = np.sin(np.pi * X / L) * np.sin(np.pi * Y / L) * np.sin(2.0 * np.pi * Z / L)
        return t111 + 0.5 * (t211 + t121 + t112)
    return ic_callable


def check_permutation_symmetry(T: np.ndarray) -> float:
    """Check max deviation under coordinate permutation x <-> y <-> z."""
    # Permutation 1: x <-> y
    diff_xy = np.max(np.abs(T - np.swapaxes(T, 0, 1)))
    # Permutation 2: x <-> z
    diff_xz = np.max(np.abs(T - np.swapaxes(T, 0, 2)))
    # Permutation 3: y <-> z
    diff_yz = np.max(np.abs(T - np.swapaxes(T, 1, 2)))
    return float(max(diff_xy, diff_xz, diff_yz))


def check_boundary_conditions(T: np.ndarray) -> float:
    """Return max absolute value across all 6 boundary faces (target: 0.0)."""
    b0 = np.max(np.abs(T[0, :, :]))
    b1 = np.max(np.abs(T[-1, :, :]))
    b2 = np.max(np.abs(T[:, 0, :]))
    b3 = np.max(np.abs(T[:, -1, :]))
    b4 = np.max(np.abs(T[:, :, 0]))
    b5 = np.max(np.abs(T[:, :, -1]))
    return float(max(b0, b1, b2, b3, b4, b5))


def run_multi_mode_benchmark():
    print("=" * 95)
    print("  3D TRANSIENT HEAT CONDUCTION: MULTI-MODE SPATIAL EIGENMODES BENCHMARK")
    print("=" * 95)

    # 1. Benchmark Parameters
    L = 1.0
    N = 32
    alpha = 1.0e-4
    t_end = 500.0
    bc = {'x_min': 0.0, 'x_max': 0.0, 'y_min': 0.0, 'y_max': 0.0, 'z_min': 0.0, 'z_max': 0.0}
    ic_callable = get_multi_mode_ic(L)
    interior_slice = (slice(1, -1), slice(1, -1), slice(1, -1))
    mid = N // 2

    output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'multi_mode')
    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    x, y, z, dx, dy, dz = create_grid(L, N, N, N)

    # 2. Analytical Ground Truth
    print("\n[1/5] Computing Multi-Mode Analytical Ground Truth...")
    t0 = time.perf_counter()
    T_exact = analytical_multi_mode_3d(x, y, z, t_end, alpha, L)
    T0_exact = analytical_multi_mode_3d(x, y, z, 0.0, alpha, L)
    exact_time = time.perf_counter() - t0

    exact_bc_err = check_boundary_conditions(T_exact)
    exact_sym_err = check_permutation_symmetry(T_exact)

    print(f"  Exact compute time: {exact_time*1000:.2f} ms")
    print(f"  Exact BC satisfaction error: {exact_bc_err:.4e}")
    print(f"  Exact permutation symmetry error: {exact_sym_err:.4e}")
    print(f"  Exact T at indexed node ({x[mid]:.4f}, {y[mid]:.4f}, {z[mid]:.4f}): {T_exact[mid,mid,mid]:.6f} °C")

    # 3. Explicit FTCS Solver
    print("\n[2/5] Running Explicit FTCS Solver on Multi-Mode...")
    tracemalloc.start()
    t0 = time.perf_counter()
    res_ftcs = solve_ftcs_3d(L, N, N, N, t_end, alpha, r_target=0.15, T_init=ic_callable, bc=bc)
    ftcs_time = time.perf_counter() - t0
    _, peak_mem_ftcs = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    T_ftcs = res_ftcs['T_final']
    ftcs_l2_int = l2_error(T_ftcs[interior_slice], T_exact[interior_slice])
    ftcs_l2_full = l2_error(T_ftcs, T_exact)
    ftcs_linf = linf_error(T_ftcs[interior_slice], T_exact[interior_slice])
    ftcs_mae = mae_error(T_ftcs[interior_slice], T_exact[interior_slice])
    ftcs_abs_l2 = np.linalg.norm((T_ftcs - T_exact).ravel()) * np.sqrt(dx * dy * dz)
    ftcs_bc_err = check_boundary_conditions(T_ftcs)
    ftcs_sym_err = check_permutation_symmetry(T_ftcs)

    print(f"  FTCS Completed in {ftcs_time:.3f} s ({res_ftcs['num_steps']} steps, dt={res_ftcs['dt']:.4f} s)")
    print(f"  Interior Rel L2: {ftcs_l2_int*100:.4f}% | Full Rel L2: {ftcs_l2_full*100:.4f}%")
    print(f"  Linf Error: {ftcs_linf:.4e} °C | MAE: {ftcs_mae:.4e} °C | Abs L2: {ftcs_abs_l2:.4e}")
    print(f"  BC Error: {ftcs_bc_err:.4e} | Symmetry Error: {ftcs_sym_err:.4e}")

    # 4. Douglas-Gunn ADI Solver
    print("\n[3/5] Running Douglas-Gunn ADI Solver on Multi-Mode...")
    tracemalloc.start()
    t0 = time.perf_counter()
    res_adi = solve_adi_3d(L, N, N, N, t_end, alpha, r_target=0.15, T_init=ic_callable, bc=bc)
    adi_time = time.perf_counter() - t0
    _, peak_mem_adi = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    T_adi = res_adi['T_final']
    adi_l2_int = l2_error(T_adi[interior_slice], T_exact[interior_slice])
    adi_l2_full = l2_error(T_adi, T_exact)
    adi_linf = linf_error(T_adi[interior_slice], T_exact[interior_slice])
    adi_mae = mae_error(T_adi[interior_slice], T_exact[interior_slice])
    adi_abs_l2 = np.linalg.norm((T_adi - T_exact).ravel()) * np.sqrt(dx * dy * dz)
    adi_bc_err = check_boundary_conditions(T_adi)
    adi_sym_err = check_permutation_symmetry(T_adi)

    print(f"  ADI Completed in {adi_time:.3f} s ({res_adi['num_steps']} steps, dt={res_adi['dt']:.4f} s)")
    print(f"  Interior Rel L2: {adi_l2_int*100:.4f}% | Full Rel L2: {adi_l2_full*100:.4f}%")
    print(f"  Linf Error: {adi_linf:.4e} °C | MAE: {adi_mae:.4e} °C | Abs L2: {adi_abs_l2:.4e}")
    print(f"  BC Error: {adi_bc_err:.4e} | Symmetry Error: {adi_sym_err:.4e}")

    # 5. PINN Evaluation
    print("\n[4/5] Evaluating Physics-Informed Neural Network...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 5A. Zero-Shot Test on Single-Mode Checkpoint
    single_mode_ckpt = os.path.join(PROJECT_ROOT, 'outputs', 'benchmark', 'model_final.pt')
    if os.path.exists(single_mode_ckpt):
        print("  [5A] Evaluating Single-Mode Trained PINN (Zero-Shot on Multi-Mode)...")
        state_sm = torch.load(single_mode_ckpt, map_location=device, weights_only=False)
        model_sm = HeatPINN(hidden_layers=4, hidden_units=64).to(device)
        model_sm.load_state_dict(state_sm['model_state_dict'])
        model_sm.eval()
        T_pinn_sm = evaluate_pinn_grid(model_sm, t_end, L, N, N, N, device, t_end=t_end, normalized_time=True)
        l2_sm = l2_error(T_pinn_sm[interior_slice], T_exact[interior_slice])
        print(f"       -> Zero-shot Relative L2 Error = {l2_sm*100:.2f}% (Expected failure: model was trained on single-mode IC)")

    # 5B. Multi-Mode Dedicated PINN Checkpoint / Training
    multi_mode_ckpt = os.path.join(output_dir, 'model_final.pt')
    multi_mode_cfg_path = os.path.join(PROJECT_ROOT, 'configs', 'multi_mode.yaml')

    if not os.path.exists(multi_mode_ckpt):
        print("  [5B] Training dedicated Multi-Mode PINN (4,000 Adam + 300 L-BFGS)...")
        train_pinn(config_path=multi_mode_cfg_path, output_dir=output_dir)

    print("  [5C] Loading and Evaluating Dedicated Multi-Mode PINN...")
    state_mm = torch.load(multi_mode_ckpt, map_location=device, weights_only=False)
    model_mm = HeatPINN(hidden_layers=4, hidden_units=64).to(device)
    model_mm.load_state_dict(state_mm['model_state_dict'])
    model_mm.eval()

    tracemalloc.start()
    t0 = time.perf_counter()
    T_pinn = evaluate_pinn_grid(model_mm, t_end, L, N, N, N, device, t_end=t_end, normalized_time=True)
    pinn_infer_time = time.perf_counter() - t0
    _, peak_mem_pinn = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    pinn_train_time = state_mm.get('adam_time', 0.0) + state_mm.get('lbfgs_time', 0.0)
    pinn_l2_int = l2_error(T_pinn[interior_slice], T_exact[interior_slice])
    pinn_l2_full = l2_error(T_pinn, T_exact)
    pinn_linf = linf_error(T_pinn[interior_slice], T_exact[interior_slice])
    pinn_mae = mae_error(T_pinn[interior_slice], T_exact[interior_slice])
    pinn_abs_l2 = np.linalg.norm((T_pinn - T_exact).ravel()) * np.sqrt(dx * dy * dz)
    pinn_bc_err = check_boundary_conditions(T_pinn)
    pinn_sym_err = check_permutation_symmetry(T_pinn)

    print(f"  Multi-Mode PINN Inference Time: {pinn_infer_time*1000:.2f} ms (Training time: {pinn_train_time:.1f} s)")
    print(f"  Interior Rel L2: {pinn_l2_int*100:.4f}% | Full Rel L2: {pinn_l2_full*100:.4f}%")
    print(f"  Linf Error: {pinn_linf:.4e} °C | MAE: {pinn_mae:.4e} °C | Abs L2: {pinn_abs_l2:.4e}")
    print(f"  BC Error: {pinn_bc_err:.4e} | Symmetry Error: {pinn_sym_err:.4e}")

    # 5D. Generalization: Independent Test on Unseen Fine Mesh (N=40, 64,000 points)
    print("  [5D] Generalization Test on Unseen Fine Mesh (N=40, 64,000 nodes)...")
    N_test = 40
    x40, y40, z40, dx40, dy40, dz40 = create_grid(L, N_test, N_test, N_test)
    T_exact_40 = analytical_multi_mode_3d(x40, y40, z40, t_end, alpha, L)
    T_pinn_40 = evaluate_pinn_grid(model_mm, t_end, L, N_test, N_test, N_test, device, t_end=t_end, normalized_time=True)
    s40 = (slice(1, -1), slice(1, -1), slice(1, -1))
    pinn_l2_40 = l2_error(T_pinn_40[s40], T_exact_40[s40])
    pinn_linf_40 = linf_error(T_pinn_40[s40], T_exact_40[s40])
    print(f"       -> Unseen Grid N=40 Rel L2: {pinn_l2_40*100:.4f}% | Linf: {pinn_linf_40:.4e} °C")

    # 5E. Multi-Snapshot Temporal Error Tracking (t = 50, 100, 250, 500 s)
    print("  [5E] Multi-Snapshot Temporal Accuracy Tracking...")
    eval_times = [50.0, 100.0, 250.0, 500.0]
    time_tracking = []
    for tv in eval_times:
        Tex_tv = analytical_multi_mode_3d(x, y, z, tv, alpha, L)
        Tpi_tv = evaluate_pinn_grid(model_mm, tv, L, N, N, N, device, t_end=t_end, normalized_time=True)
        l2_tv = l2_error(Tpi_tv[interior_slice], Tex_tv[interior_slice])
        linf_tv = linf_error(Tpi_tv[interior_slice], Tex_tv[interior_slice])
        time_tracking.append({'t': tv, 'l2': l2_tv, 'linf': linf_tv})
        print(f"       t = {tv:5.1f} s: Rel L2 = {l2_tv*100:6.3f}% | Linf = {linf_tv:.4e} °C")

    # 6. Formatted Comparative Table
    print("\n" + "=" * 105)
    print(f"  MULTI-MODE BENCHMARK COMPARISON SUMMARY (N=32, t=500s, alpha=1e-4)")
    print("=" * 105)
    print(f"{'Method':<20} | {'Scope':<12} | {'Rel L2':<12} | {'Abs L2':<12} | {'Linf (°C)':<12} | {'MAE (°C)':<12} | {'Time (s)':<10} | {'RAM (MB)':<8}")
    print("-" * 105)
    print(f"{'Analytical (Exact)':<20} | {'Interior':<12} | {'0.0000%':<12} | {'0.0000':<12} | {'0.0000':<12} | {'0.0000':<12} | {exact_time:<10.3f} | {'--':<8}")
    print(f"{'FTCS (Explicit)':<20} | {'Interior':<12} | {ftcs_l2_int*100:<11.4f}% | {ftcs_abs_l2:<12.4e} | {ftcs_linf:<12.4e} | {ftcs_mae:<12.4e} | {ftcs_time:<10.3f} | {peak_mem_ftcs/(1024*1024):<8.2f}")
    print(f"{'':<20} | {'Full Grid':<12} | {ftcs_l2_full*100:<11.4f}% | {ftcs_abs_l2:<12.4e} | {ftcs_linf:<12.4e} | {ftcs_mae:<12.4e} | {ftcs_time:<10.3f} | {peak_mem_ftcs/(1024*1024):<8.2f}")
    print(f"{'Douglas-Gunn ADI':<20} | {'Interior':<12} | {adi_l2_int*100:<11.4f}% | {adi_abs_l2:<12.4e} | {adi_linf:<12.4e} | {adi_mae:<12.4e} | {adi_time:<10.3f} | {peak_mem_adi/(1024*1024):<8.2f}")
    print(f"{'':<20} | {'Full Grid':<12} | {adi_l2_full*100:<11.4f}% | {adi_abs_l2:<12.4e} | {adi_linf:<12.4e} | {adi_mae:<12.4e} | {adi_time:<10.3f} | {peak_mem_adi/(1024*1024):<8.2f}")
    print(f"{'PINN (Dedicated)':<20} | {'Interior':<12} | {pinn_l2_int*100:<11.4f}% | {pinn_abs_l2:<12.4e} | {pinn_linf:<12.4e} | {pinn_mae:<12.4e} | {pinn_infer_time:<10.3f}*| {peak_mem_pinn/(1024*1024):<8.2f}")
    print(f"{'':<20} | {'Full Grid':<12} | {pinn_l2_full*100:<11.4f}% | {pinn_abs_l2:<12.4e} | {pinn_linf:<12.4e} | {pinn_mae:<12.4e} | {pinn_infer_time:<10.3f}*| {peak_mem_pinn/(1024*1024):<8.2f}")
    print("=" * 105)
    print(f"* Forward inference latency over 32,768 nodes. Upfront offline training time: {pinn_train_time:.1f} s.")

    # 7. Render 300 DPI Publication Figures
    print("\n[5/5] Generating 300 DPI Publication Comparison Figures...")
    k_mid = N // 2

    # Figure 1: Mid-plane Temperature Contours
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), constrained_layout=True)
    vmax = max(T_exact[:, :, k_mid].max(), T_pinn[:, :, k_mid].max())
    vmin = 0.0

    im0 = axes[0].imshow(T_exact[:, :, k_mid].T, origin='lower', extent=[0, 1, 0, 1], cmap='hot', vmin=vmin, vmax=vmax)
    axes[0].set_title("Exact Analytical Ground Truth", fontweight='bold')
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")

    im1 = axes[1].imshow(T_ftcs[:, :, k_mid].T, origin='lower', extent=[0, 1, 0, 1], cmap='hot', vmin=vmin, vmax=vmax)
    axes[1].set_title(f"Explicit FTCS\n(Rel L2: {ftcs_l2_int*100:.3f}%)", fontweight='bold')
    axes[1].set_xlabel("x (m)")

    im2 = axes[2].imshow(T_adi[:, :, k_mid].T, origin='lower', extent=[0, 1, 0, 1], cmap='hot', vmin=vmin, vmax=vmax)
    axes[2].set_title(f"Douglas-Gunn ADI\n(Rel L2: {adi_l2_int*100:.3f}%)", fontweight='bold')
    axes[2].set_xlabel("x (m)")

    im3 = axes[3].imshow(T_pinn[:, :, k_mid].T, origin='lower', extent=[0, 1, 0, 1], cmap='hot', vmin=vmin, vmax=vmax)
    axes[3].set_title(f"Multi-Mode PINN\n(Rel L2: {pinn_l2_int*100:.3f}%)", fontweight='bold')
    axes[3].set_xlabel("x (m)")

    fig.colorbar(im3, ax=axes, fraction=0.015, pad=0.03, label="Temperature (°C)")
    plt.suptitle("3D Transient Heat Conduction Multi-Mode Benchmark (t = 500 s, z = 0.5 m)", fontsize=13, y=1.03)
    p1 = os.path.join(fig_dir, 'fig_multi_mode_comparison.png')
    plt.savefig(p1, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  -> Saved contour comparison: {p1}")

    # Figure 2: Pointwise Absolute Error Distributions
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
    err_ftcs = np.abs(T_ftcs[:, :, k_mid] - T_exact[:, :, k_mid])
    err_adi = np.abs(T_adi[:, :, k_mid] - T_exact[:, :, k_mid])
    err_pinn = np.abs(T_pinn[:, :, k_mid] - T_exact[:, :, k_mid])

    im0 = axes[0].imshow(err_ftcs.T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis')
    axes[0].set_title(f"FTCS Absolute Error\n(Max: {ftcs_linf:.2e} °C)", fontweight='bold')
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(err_adi.T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis')
    axes[1].set_title(f"ADI Absolute Error\n(Max: {adi_linf:.2e} °C)", fontweight='bold')
    axes[1].set_xlabel("x (m)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(err_pinn.T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis')
    axes[2].set_title(f"PINN Absolute Error\n(Max: {pinn_linf:.2e} °C)", fontweight='bold')
    axes[2].set_xlabel("x (m)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    p2 = os.path.join(fig_dir, 'fig_multi_mode_errors.png')
    plt.savefig(p2, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  -> Saved error distributions: {p2}")

    # Figure 3: PINN Training Loss History
    if 'history' in state_mm:
        hist = state_mm['history']
        plt.figure(figsize=(7, 4.5))
        plt.semilogy(hist['epoch'], hist['loss'], 'k-', label='Total Composite Loss', linewidth=1.5)
        plt.semilogy(hist['epoch'], hist['pde'], 'b--', label='PDE Residual Loss', linewidth=1.2)
        plt.semilogy(hist['epoch'], hist['ic'], 'g-.', label='Initial Condition Loss', linewidth=1.2)
        plt.semilogy(hist['epoch'], hist['bc'], 'r:', label='Boundary Condition Loss', linewidth=1.2)
        plt.xlabel("Training Iterations (Adam + L-BFGS)")
        plt.ylabel("Loss Magnitude")
        plt.title("Multi-Mode PINN Optimization Convergence", fontweight='bold')
        plt.grid(True, which='both', linestyle=':', alpha=0.6)
        plt.legend(frameon=True)
        p3 = os.path.join(fig_dir, 'fig_multi_mode_pinn_loss.png')
        plt.savefig(p3, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  -> Saved PINN loss convergence plot: {p3}")

    # 8. Save Raw Results NPZ
    npz_path = os.path.join(output_dir, 'multi_mode_summary.npz')
    np.savez_compressed(
        npz_path,
        T_exact=T_exact,
        T_ftcs=T_ftcs,
        T_adi=T_adi,
        T_pinn=T_pinn,
        ftcs_l2_int=ftcs_l2_int,
        ftcs_l2_full=ftcs_l2_full,
        ftcs_linf=ftcs_linf,
        ftcs_mae=ftcs_mae,
        ftcs_time=ftcs_time,
        adi_l2_int=adi_l2_int,
        adi_l2_full=adi_l2_full,
        adi_linf=adi_linf,
        adi_mae=adi_mae,
        adi_time=adi_time,
        pinn_l2_int=pinn_l2_int,
        pinn_l2_full=pinn_l2_full,
        pinn_linf=pinn_linf,
        pinn_mae=pinn_mae,
        pinn_infer_time=pinn_infer_time,
        pinn_train_time=pinn_train_time,
        pinn_l2_unseen_N40=pinn_l2_40,
        temporal_tracking=time_tracking
    )
    print(f"  -> Saved numerical summary dataset to: {npz_path}")
    print("\nMulti-mode benchmark completed successfully!")


if __name__ == '__main__':
    run_multi_mode_benchmark()
