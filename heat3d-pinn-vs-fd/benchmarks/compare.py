"""
Comprehensive Head-to-Head Comparative Benchmark:
FTCS vs. Douglas-Gunn ADI vs. Physics-Informed Neural Network (PINN)

Evaluates accuracy (relative L2, L_inf, MAE over both interior and full grid),
temperatures at the central indexed node (16/31, 16/31, 16/31) and geometric center (0.5, 0.5, 0.5),
wall-clock execution time, and Python heap memory footprint (via tracemalloc)
for 3D transient heat conduction in a unit cube against an exact analytical ground truth.
"""
import os
import sys
import time
import tracemalloc
import numpy as np
import torch

# Ensure project root is in python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from solver_3d.utils import create_grid, l2_error, linf_error, mae_error
from solver_3d.ftcs_3d import solve_ftcs_3d
from solver_3d.adi_3d import solve_adi_3d
from solver_3d.analytical_3d import analytical_cooling_cube_3d, analytical_single_mode_3d
from pinn.model import HeatPINN
from pinn.evaluate import evaluate_pinn_grid


def run_benchmark(
    L: float = 1.0,
    N: int = 32,
    t_end: float = 500.0,
    alpha: float = 1e-4,
    problem_type: str = 'single_mode',
    T_init: float = 100.0,
    pinn_model_path: str = None
) -> dict:
    bc = {'x_min': 0.0, 'x_max': 0.0, 'y_min': 0.0, 'y_max': 0.0, 'z_min': 0.0, 'z_max': 0.0}
    x, y, z, dx, dy, dz = create_grid(L, N, N, N)
    mid = N // 2  # for N=32, index 16 corresponds to x = 16/31 ~ 0.51613
    interior_slice = (slice(1, -1), slice(1, -1), slice(1, -1))

    print("=" * 95)
    print("  3D TRANSIENT HEAT CONDUCTION COMPARATIVE BENCHMARK")
    print(f"  Benchmark Type: {problem_type.upper()} | Domain: {L}x{L}x{L} m^3 | Grid: {N}x{N}x{N} ({N**3} nodes)")
    print(f"  Diffusivity alpha: {alpha} m^2/s | End Time: {t_end} s (Fo = {alpha*t_end/L**2:.4f})")
    print("=" * 95)

    # 1. Analytical Ground Truth
    results = {}
    t0 = time.perf_counter()
    if problem_type == 'single_mode':
        print("\n[1/4] Computing Analytical Ground Truth (Single Harmonic Mode)...")
        T_exact = analytical_single_mode_3d(x, y, z, t_end, alpha, L)
        ic_spec = lambda X, Y, Z: np.sin(np.pi * X / L) * np.sin(np.pi * Y / L) * np.sin(np.pi * Z / L)
        exact_geom_center = float(np.exp(-3.0 * np.pi**2 * alpha * t_end / (L**2)) * (np.sin(0.5 * np.pi))**3)
    else:
        print("\n[1/4] Computing Analytical Ground Truth (Triple Fourier Series)...")
        T_exact = analytical_cooling_cube_3d(x, y, z, t_end, alpha, L, T_init, n_terms=30)
        ic_spec = T_init
        exact_geom_center = float(T_exact[mid, mid, mid])

    exact_time = time.perf_counter() - t0
    exact_node_center = float(T_exact[mid, mid, mid])
    print(f"  Analytical compute time: {exact_time:.3f}s")
    print(f"  Exact T at central indexed node ({x[mid]:.5f}, {y[mid]:.5f}, {z[mid]:.5f}): {exact_node_center:.6f}°C")
    print(f"  Exact T at geometric center (0.50000, 0.50000, 0.50000): {exact_geom_center:.6f}°C")

    # 2. FTCS (Explicit FDM)
    print("\n[2/4] Executing FTCS Solver (Vectorized 3D Central Difference)...")
    tracemalloc.start()
    t0 = time.perf_counter()
    ftcs_res = solve_ftcs_3d(L, N, N, N, t_end, alpha, r_target=0.15, T_init=ic_spec, bc=bc)
    ftcs_wall_time = time.perf_counter() - t0
    _, peak_mem_ftcs = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    T_ftcs = ftcs_res['T_final']
    ftcs_l2_int = l2_error(T_ftcs[interior_slice], T_exact[interior_slice])
    ftcs_linf_int = linf_error(T_ftcs[interior_slice], T_exact[interior_slice])
    ftcs_mae_int = mae_error(T_ftcs[interior_slice], T_exact[interior_slice])

    ftcs_l2_full = l2_error(T_ftcs, T_exact)
    ftcs_linf_full = linf_error(T_ftcs, T_exact)
    ftcs_mae_full = mae_error(T_ftcs, T_exact)

    ftcs_node_center = float(T_ftcs[mid, mid, mid])

    results['FTCS'] = {
        'T': T_ftcs,
        'wall_time': ftcs_wall_time,
        'steps': ftcs_res['num_steps'],
        'dt': ftcs_res['dt'],
        'r': ftcs_res['r'],
        'peak_mem_mb': peak_mem_ftcs / (1024 * 1024),
        'l2_error': ftcs_l2_int,
        'linf_error': ftcs_linf_int,
        'mae': ftcs_mae_int,
        'l2_error_full': ftcs_l2_full,
        'linf_error_full': ftcs_linf_full,
        'mae_full': ftcs_mae_full,
        'node_center_T': ftcs_node_center,
    }
    print(f"  FTCS Completed in {ftcs_wall_time:.3f}s ({ftcs_res['num_steps']} steps, dt={ftcs_res['dt']:.4f}s)")
    print(f"  Interior (30^3): Rel L2 = {ftcs_l2_int:.4e} ({ftcs_l2_int*100:.3f}%) | Linf = {ftcs_linf_int:.4e} | MAE = {ftcs_mae_int:.4e}")
    print(f"  Full Grid (32^3): Rel L2 = {ftcs_l2_full:.4e} ({ftcs_l2_full*100:.3f}%) | Linf = {ftcs_linf_full:.4e} | MAE = {ftcs_mae_full:.4e}")
    print(f"  Node Center T: {ftcs_node_center:.6f}°C")

    # 3. Douglas-Gunn ADI (Implicit FDM)
    print("\n[3/4] Executing Douglas-Gunn ADI Solver (Directional Operator Splitting)...")
    tracemalloc.start()
    t0 = time.perf_counter()
    adi_res = solve_adi_3d(L, N, N, N, t_end, alpha, r_target=0.15, T_init=ic_spec, bc=bc)
    adi_wall_time = time.perf_counter() - t0
    _, peak_mem_adi = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    T_adi = adi_res['T_final']
    adi_l2_int = l2_error(T_adi[interior_slice], T_exact[interior_slice])
    adi_linf_int = linf_error(T_adi[interior_slice], T_exact[interior_slice])
    adi_mae_int = mae_error(T_adi[interior_slice], T_exact[interior_slice])

    adi_l2_full = l2_error(T_adi, T_exact)
    adi_linf_full = linf_error(T_adi, T_exact)
    adi_mae_full = mae_error(T_adi, T_exact)

    adi_node_center = float(T_adi[mid, mid, mid])

    results['ADI'] = {
        'T': T_adi,
        'wall_time': adi_wall_time,
        'steps': adi_res['num_steps'],
        'dt': adi_res['dt'],
        'r': adi_res['r'],
        'peak_mem_mb': peak_mem_adi / (1024 * 1024),
        'l2_error': adi_l2_int,
        'linf_error': adi_linf_int,
        'mae': adi_mae_int,
        'l2_error_full': adi_l2_full,
        'linf_error_full': adi_linf_full,
        'mae_full': adi_mae_full,
        'node_center_T': adi_node_center,
    }
    print(f"  ADI Completed in {adi_wall_time:.3f}s ({adi_res['num_steps']} steps, dt={adi_res['dt']:.4f}s)")
    print(f"  Interior (30^3): Rel L2 = {adi_l2_int:.4e} ({adi_l2_int*100:.3f}%) | Linf = {adi_linf_int:.4e} | MAE = {adi_mae_int:.4e}")
    print(f"  Full Grid (32^3): Rel L2 = {adi_l2_full:.4e} ({adi_l2_full*100:.3f}%) | Linf = {adi_linf_full:.4e} | MAE = {adi_mae_full:.4e}")
    print(f"  Node Center T: {adi_node_center:.6f}°C")

    # 4. PINN (Physics-Informed Neural Network)
    print("\n[4/4] Evaluating Physics-Informed Neural Network...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pinn_trained = False
    
    if pinn_model_path and os.path.exists(pinn_model_path):
        checkpoint = torch.load(pinn_model_path, map_location=device)
        
        # Check architecture configuration
        if 'config' in checkpoint and 'pinn' in checkpoint['config']:
            pinn_cfg = checkpoint['config']['pinn']
            layers = pinn_cfg.get('hidden_layers', 4)
            units = pinn_cfg.get('hidden_units', 64)
            normalized_time = pinn_cfg.get('normalized_time', True)
        else:
            layers, units = 4, 64
            normalized_time = True

        model = HeatPINN(hidden_layers=layers, hidden_units=units).to(device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model.eval()

        tracemalloc.start()
        t0 = time.perf_counter()
        T_pinn = evaluate_pinn_grid(model, t_end, L, N, N, N, device, t_end=t_end, normalized_time=normalized_time)
        pinn_eval_time = time.perf_counter() - t0
        _, peak_mem_pinn = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        pinn_l2_int = l2_error(T_pinn[interior_slice], T_exact[interior_slice])
        pinn_linf_int = linf_error(T_pinn[interior_slice], T_exact[interior_slice])
        pinn_mae_int = mae_error(T_pinn[interior_slice], T_exact[interior_slice])

        pinn_l2_full = l2_error(T_pinn, T_exact)
        pinn_linf_full = linf_error(T_pinn, T_exact)
        pinn_mae_full = mae_error(T_pinn, T_exact)

        pinn_node_center = float(T_pinn[mid, mid, mid])

        # Evaluate PINN directly at true geometric center (0.5, 0.5, 0.5, t_end)
        with torch.no_grad():
            t_input_geom = 1.0 if normalized_time else t_end
            inp_geom = torch.tensor([[0.5, 0.5, 0.5, t_input_geom]], dtype=torch.float32, device=device)
            pinn_geom_center = float(model(inp_geom).item())

        training_time = checkpoint.get('adam_time', 0.0) + checkpoint.get('lbfgs_time', 0.0)

        results['PINN'] = {
            'T': T_pinn,
            'inference_time': pinn_eval_time,
            'training_time': training_time,
            'peak_mem_mb': peak_mem_pinn / (1024 * 1024),
            'l2_error': pinn_l2_int,
            'linf_error': pinn_linf_int,
            'mae': pinn_mae_int,
            'l2_error_full': pinn_l2_full,
            'linf_error_full': pinn_linf_full,
            'mae_full': pinn_mae_full,
            'node_center_T': pinn_node_center,
            'geom_center_T': pinn_geom_center,
            'available': True
        }
        pinn_trained = True
        print(f"  PINN Inference Time: {pinn_eval_time:.3f}s (Prior training: {training_time:.1f}s)")
        print(f"  Interior (30^3): Rel L2 = {pinn_l2_int:.4e} ({pinn_l2_int*100:.3f}%) | Linf = {pinn_linf_int:.4e} | MAE = {pinn_mae_int:.4e}")
        print(f"  Full Grid (32^3): Rel L2 = {pinn_l2_full:.4e} ({pinn_l2_full*100:.3f}%) | Linf = {pinn_linf_full:.4e} | MAE = {pinn_mae_full:.4e}")
        print(f"  Node Center T: {pinn_node_center:.6f}°C | Geom Center T: {pinn_geom_center:.6f}°C")
    else:
        print("  [Notice] PINN model checkpoint not specified or not found. Skipping PINN evaluation.")
        results['PINN'] = {'available': False}

    # Consolidated Results Summary Table
    print("\n" + "=" * 105)
    print("  CONSOLIDATED BENCHMARK SUMMARY TABLE: INTERIOR DOMAIN (30^3 NODES)")
    print("=" * 105)
    print(f"{'Method':<18s} | {'Rel L2 Error':<14s} | {'L_inf Error':<12s} | {'MAE':<12s} | {'Node Center T':<14s} | {'Time (s)':<10s} | {'Heap (MB)':<10s}")
    print("-" * 105)
    print(f"{'Analytical':<18s} | {'0.0000e+00':<14s} | {'0.0000e+00':<12s} | {'0.0000e+00':<12s} | {exact_node_center:<14.6f} | {exact_time:<10.3f} | {'--':<10s}")
    print(f"{'FTCS (Explicit)':<18s} | {results['FTCS']['l2_error']:<14.4e} | {results['FTCS']['linf_error']:<12.4e} | {results['FTCS']['mae']:<12.4e} | {results['FTCS']['node_center_T']:<14.6f} | {results['FTCS']['wall_time']:<10.3f} | {results['FTCS']['peak_mem_mb']:<10.2f}")
    print(f"{'Douglas-Gunn ADI':<18s} | {results['ADI']['l2_error']:<14.4e} | {results['ADI']['linf_error']:<12.4e} | {results['ADI']['mae']:<12.4e} | {results['ADI']['node_center_T']:<14.6f} | {results['ADI']['wall_time']:<10.3f} | {results['ADI']['peak_mem_mb']:<10.2f}")
    if pinn_trained:
        print(f"{'PINN (Mesh-free)':<18s} | {results['PINN']['l2_error']:<14.4e} | {results['PINN']['linf_error']:<12.4e} | {results['PINN']['mae']:<12.4e} | {results['PINN']['node_center_T']:<14.6f} | {results['PINN']['inference_time']:<10.3f}*| {results['PINN']['peak_mem_mb']:<10.2f}")

    print("\n" + "=" * 105)
    print("  CONSOLIDATED BENCHMARK SUMMARY TABLE: FULL GRID (32^3 NODES)")
    print("=" * 105)
    print(f"{'Method':<18s} | {'Rel L2 Error':<14s} | {'L_inf Error':<12s} | {'MAE':<12s} | {'Geom Center T':<14s} | {'Time (s)':<10s} | {'Heap (MB)':<10s}")
    print("-" * 105)
    print(f"{'Analytical':<18s} | {'0.0000e+00':<14s} | {'0.0000e+00':<12s} | {'0.0000e+00':<12s} | {exact_geom_center:<14.6f} | {exact_time:<10.3f} | {'--':<10s}")
    print(f"{'FTCS (Explicit)':<18s} | {results['FTCS']['l2_error_full']:<14.4e} | {results['FTCS']['linf_error_full']:<12.4e} | {results['FTCS']['mae_full']:<12.4e} | {results['FTCS']['node_center_T']:<14.6f}*| {results['FTCS']['wall_time']:<10.3f} | {results['FTCS']['peak_mem_mb']:<10.2f}")
    print(f"{'Douglas-Gunn ADI':<18s} | {results['ADI']['l2_error_full']:<14.4e} | {results['ADI']['linf_error_full']:<12.4e} | {results['ADI']['mae_full']:<12.4e} | {results['ADI']['node_center_T']:<14.6f}*| {results['ADI']['wall_time']:<10.3f} | {results['ADI']['peak_mem_mb']:<10.2f}")
    if pinn_trained:
        print(f"{'PINN (Mesh-free)':<18s} | {results['PINN']['l2_error_full']:<14.4e} | {results['PINN']['linf_error_full']:<12.4e} | {results['PINN']['mae_full']:<12.4e} | {results['PINN']['geom_center_T']:<14.6f} | {results['PINN']['inference_time']:<10.3f}*| {results['PINN']['peak_mem_mb']:<10.2f}")
    print("  *Memory represents peak Python heap allocation tracked via tracemalloc.")
    print("=" * 105)

    # Save benchmark result array
    save_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'benchmarks')
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'benchmark_summary_N{N}.npz')
    
    save_dict = {
        'x': x, 'y': y, 'z': z,
        'problem_type': problem_type,
        'T_exact': T_exact,
        'T_ftcs': T_ftcs,
        'T_adi': T_adi,
        'exact_center': exact_node_center,
        'exact_node_center': exact_node_center,
        'exact_geom_center': exact_geom_center,
        # FTCS
        'ftcs_l2': ftcs_l2_int,
        'ftcs_linf': ftcs_linf_int,
        'ftcs_mae': ftcs_mae_int,
        'ftcs_l2_full': ftcs_l2_full,
        'ftcs_linf_full': ftcs_linf_full,
        'ftcs_mae_full': ftcs_mae_full,
        'ftcs_node_center': ftcs_node_center,
        'ftcs_wall_time': ftcs_wall_time,
        'ftcs_peak_mem_mb': results['FTCS']['peak_mem_mb'],
        # ADI
        'adi_l2': adi_l2_int,
        'adi_linf': adi_linf_int,
        'adi_mae': adi_mae_int,
        'adi_l2_full': adi_l2_full,
        'adi_linf_full': adi_linf_full,
        'adi_mae_full': adi_mae_full,
        'adi_node_center': adi_node_center,
        'adi_wall_time': adi_wall_time,
        'adi_peak_mem_mb': results['ADI']['peak_mem_mb'],
    }
    if pinn_trained:
        save_dict['T_pinn'] = results['PINN']['T']
        save_dict['pinn_l2'] = pinn_l2_int
        save_dict['pinn_linf'] = pinn_linf_int
        save_dict['pinn_mae'] = pinn_mae_int
        save_dict['pinn_l2_full'] = pinn_l2_full
        save_dict['pinn_linf_full'] = pinn_linf_full
        save_dict['pinn_mae_full'] = pinn_mae_full
        save_dict['pinn_node_center'] = pinn_node_center
        save_dict['pinn_geom_center'] = results['PINN']['geom_center_T']
        save_dict['pinn_inference_time'] = results['PINN']['inference_time']
        save_dict['pinn_training_time'] = results['PINN']['training_time']
        save_dict['pinn_peak_mem_mb'] = results['PINN']['peak_mem_mb']

    np.savez(save_path, **save_dict)
    print(f"\nBenchmark datasets and fields saved to: {save_path}")

    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run 3D transient heat comparative benchmark')
    parser.add_argument('--problem', type=str, default='single_mode', choices=['single_mode', 'cooling_cube'])
    parser.add_argument('--N', type=int, default=32)
    parser.add_argument('--t_end', type=float, default=500.0)
    parser.add_argument('--pinn_model', type=str, default=None)
    args = parser.parse_args()

    pinn_path = args.pinn_model
    if pinn_path is None:
        proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidates = [
            os.path.join(proj_root, 'outputs', 'benchmark', 'model_final.pt'),
            os.path.join(proj_root, 'outputs', 'model_final.pt'),
            os.path.join(proj_root, 'outputs', 'pilot', 'model_final.pt'),
        ]
        for c in candidates:
            if os.path.exists(c):
                pinn_path = c
                break

    run_benchmark(N=args.N, t_end=args.t_end, problem_type=args.problem, pinn_model_path=pinn_path)
