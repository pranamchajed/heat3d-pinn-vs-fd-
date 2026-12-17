"""
Stage 2: Rigorous Runtime Benchmark with Warm-Up and Multi-Repetition Timing.
=============================================================================
Evaluates wall-clock execution time and process-level memory footprint
for FTCS, Douglas-Gunn ADI, and PINN inference on N=32 grid with:
- At least 2 warm-up runs
- At least 10 timed repetitions per solver
- Clean separation of pure solver stepping from setup and I/O
- Controlled environment metadata and thread recording
- Machine-readable output saved to outputs/v2_runtime/
"""
import os
import sys
import time
import json
import numpy as np
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from solver_3d.utils import (
    create_grid,
    compute_dt_from_r,
    compute_fourier_number,
    initialize_temperature,
    get_process_rss_mb,
    get_environment_metadata,
    l2_error,
)
from solver_3d.ftcs_3d import solve_ftcs_3d
from solver_3d.adi_3d import solve_adi_3d
from solver_3d.analytical_3d import analytical_single_mode_3d, analytical_multi_mode_3d
from pinn.model import HeatPINN
from pinn.evaluate import evaluate_pinn_grid


def time_ftcs_execution(L, N, t_end, alpha, r_target, ic_spec, bc, n_warmup=2, n_reps=10):
    """Time pure FTCS solver across warm-up and repetitions."""
    # Warm-up
    for _ in range(n_warmup):
        _ = solve_ftcs_3d(L, N, N, N, t_end, alpha, r_target, ic_spec, bc)

    times = []
    mem_before = get_process_rss_mb()
    res = None
    for _ in range(n_reps):
        t0 = time.perf_counter()
        res = solve_ftcs_3d(L, N, N, N, t_end, alpha, r_target, ic_spec, bc)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    mem_after = get_process_rss_mb()

    return {
        'times': times,
        'mean': float(np.mean(times)),
        'std': float(np.std(times)),
        'median': float(np.median(times)),
        'min': float(np.min(times)),
        'max': float(np.max(times)),
        'dt': res['dt'],
        'num_steps': res['num_steps'],
        'r_target': r_target,
        'r_actual': res['r'],
        'rss_before_mb': mem_before,
        'rss_after_mb': mem_after,
        'result': res,
    }


def time_adi_execution(L, N, t_end, alpha, r_target, ic_spec, bc, n_warmup=2, n_reps=10):
    """Time pure ADI solver across warm-up and repetitions."""
    # Warm-up
    for _ in range(n_warmup):
        _ = solve_adi_3d(L, N, N, N, t_end, alpha, r_target, ic_spec, bc)

    times = []
    mem_before = get_process_rss_mb()
    res = None
    for _ in range(n_reps):
        t0 = time.perf_counter()
        res = solve_adi_3d(L, N, N, N, t_end, alpha, r_target, ic_spec, bc)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    mem_after = get_process_rss_mb()

    return {
        'times': times,
        'mean': float(np.mean(times)),
        'std': float(np.std(times)),
        'median': float(np.median(times)),
        'min': float(np.min(times)),
        'max': float(np.max(times)),
        'dt': res['dt'],
        'num_steps': res['num_steps'],
        'r_target': r_target,
        'r_actual': res['r'],
        'rss_before_mb': mem_before,
        'rss_after_mb': mem_after,
        'result': res,
    }


def time_pinn_inference(model, L, N, t_eval, t_end=500.0, normalized_time=True, n_warmup=2, n_reps=10):
    """Time PINN evaluation using torch.no_grad() across warm-up and repetitions."""
    model.eval()
    device = next(model.parameters()).device

    # Warm-up
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = evaluate_pinn_grid(model, t_eval, L, N, N, N, device=device,
                                   t_end=t_end, normalized_time=normalized_time)

    times = []
    mem_before = get_process_rss_mb()
    T_pinn = None
    with torch.no_grad():
        for _ in range(n_reps):
            t0 = time.perf_counter()
            T_pinn = evaluate_pinn_grid(model, t_eval, L, N, N, N, device=device,
                                        t_end=t_end, normalized_time=normalized_time)
            t1 = time.perf_counter()
            times.append(t1 - t0)
    mem_after = get_process_rss_mb()

    total_pts = N ** 3
    per_point_us = (float(np.mean(times)) / total_pts) * 1e6

    return {
        'times': times,
        'mean': float(np.mean(times)),
        'std': float(np.std(times)),
        'median': float(np.median(times)),
        'min': float(np.min(times)),
        'max': float(np.max(times)),
        'per_point_latency_us': per_point_us,
        'rss_before_mb': mem_before,
        'rss_after_mb': mem_after,
        'T_final': T_pinn,
    }


def run_benchmark(output_dir=None):
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'v2_runtime')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 90)
    print("  STAGE 2: RIGOROUS RUNTIME BENCHMARK WITH WARM-UP & MULTI-REPETITIONS")
    print("=" * 90)

    # 1. Capture environment metadata
    env_info = get_environment_metadata()
    print("Host Environment:")
    for k, v in env_info.items():
        print(f"  {k:22s}: {v}")

    # Canonical problem parameters
    L = 1.0
    N = 32
    t_end = 500.0
    alpha = 1.0e-4
    bc = {'x_min': 0.0, 'x_max': 0.0, 'y_min': 0.0, 'y_max': 0.0, 'z_min': 0.0, 'z_max': 0.0}
    ic_single = lambda X, Y, Z: np.sin(np.pi * X / L) * np.sin(np.pi * Y / L) * np.sin(np.pi * Z / L)

    x, y, z, dx, dy, dz = create_grid(L, N, N, N)
    T_exact_single = analytical_single_mode_3d(x, y, z, t_end, alpha, L)
    interior_slice = (slice(1, -1), slice(1, -1), slice(1, -1))

    # --- Benchmark 1: FTCS on Canonical N=32 ---
    print("\n[1/4] Benchmarking FTCS (N=32, r_target=0.15, 2 warm-up, 10 reps)...")
    ftcs_stats = time_ftcs_execution(L, N, t_end, alpha, r_target=0.15, ic_spec=ic_single, bc=bc)
    err_ftcs_l2 = l2_error(ftcs_stats['result']['T_final'][interior_slice], T_exact_single[interior_slice])
    print(f"  FTCS: {ftcs_stats['mean']:.4f} ± {ftcs_stats['std']:.4f} s | min: {ftcs_stats['min']:.4f} s | max: {ftcs_stats['max']:.4f} s")
    print(f"  Steps: {ftcs_stats['num_steps']} | dt: {ftcs_stats['dt']:.6f} s | r_actual: {ftcs_stats['r_actual']:.6f} | Rel L2: {err_ftcs_l2*100:.4f}%")

    # --- Benchmark 2: ADI on Canonical N=32 ---
    print("\n[2/4] Benchmarking Douglas-Gunn ADI (N=32, r_target=0.50, 2 warm-up, 10 reps)...")
    adi_stats = time_adi_execution(L, N, t_end, alpha, r_target=0.50, ic_spec=ic_single, bc=bc)
    err_adi_l2 = l2_error(adi_stats['result']['T_final'][interior_slice], T_exact_single[interior_slice])
    print(f"  ADI:  {adi_stats['mean']:.4f} ± {adi_stats['std']:.4f} s | min: {adi_stats['min']:.4f} s | max: {adi_stats['max']:.4f} s")
    print(f"  Steps: {adi_stats['num_steps']} | dt: {adi_stats['dt']:.6f} s | r_actual: {adi_stats['r_actual']:.6f} | Rel L2: {err_adi_l2*100:.4f}%")

    # --- Benchmark 3: PINN Inference (Canonical Single Mode) ---
    print("\n[3/4] Benchmarking PINN Inference (Canonical Model, 2 warm-up, 10 reps)...")
    pinn_single_ckpt = os.path.join(PROJECT_ROOT, 'outputs', 'benchmark', 'model_final.pt')
    pinn_single_stats = None
    err_pinn_single_l2 = None
    train_time_single = None
    if os.path.exists(pinn_single_ckpt):
        model_s = HeatPINN(hidden_layers=4, hidden_units=64).to('cpu')
        sd = torch.load(pinn_single_ckpt, map_location='cpu')
        model_s.load_state_dict(sd['model_state_dict'] if 'model_state_dict' in sd else sd)
        train_time_single = sd.get('adam_time', 0.0) + sd.get('lbfgs_time', 0.0)
        pinn_single_stats = time_pinn_inference(model_s, L, N, t_end, t_end=500.0, normalized_time=True)
        err_pinn_single_l2 = l2_error(pinn_single_stats['T_final'][interior_slice], T_exact_single[interior_slice])
        print(f"  PINN Single-Mode Infer: {pinn_single_stats['mean']*1000:.2f} ± {pinn_single_stats['std']*1000:.2f} ms")
        print(f"  Per-point latency: {pinn_single_stats['per_point_latency_us']:.3f} µs | Rel L2: {err_pinn_single_l2*100:.4f}%")
        print(f"  Offline training time recorded: {train_time_single:.2f} s")

    # --- Benchmark 4: PINN Inference (Multi-Mode Model) ---
    print("\n[4/4] Benchmarking PINN Inference (Multi-Mode Model, 2 warm-up, 10 reps)...")
    pinn_multi_ckpt = os.path.join(PROJECT_ROOT, 'outputs', 'multi_mode', 'model_final.pt')
    pinn_multi_stats = None
    err_pinn_multi_l2 = None
    train_time_multi = None
    T_exact_multi = analytical_multi_mode_3d(x, y, z, t_end, alpha, L)
    if os.path.exists(pinn_multi_ckpt):
        model_m = HeatPINN(hidden_layers=4, hidden_units=64).to('cpu')
        sd_m = torch.load(pinn_multi_ckpt, map_location='cpu')
        model_m.load_state_dict(sd_m['model_state_dict'] if 'model_state_dict' in sd_m else sd_m)
        train_time_multi = sd_m.get('adam_time', 0.0) + sd_m.get('lbfgs_time', 0.0)
        pinn_multi_stats = time_pinn_inference(model_m, L, N, t_end, t_end=500.0, normalized_time=True)
        err_pinn_multi_l2 = l2_error(pinn_multi_stats['T_final'][interior_slice], T_exact_multi[interior_slice])
        print(f"  PINN Multi-Mode Infer: {pinn_multi_stats['mean']*1000:.2f} ± {pinn_multi_stats['std']*1000:.2f} ms")
        print(f"  Per-point latency: {pinn_multi_stats['per_point_latency_us']:.3f} µs | Rel L2: {err_pinn_multi_l2*100:.4f}%")
        print(f"  Offline training time recorded: {train_time_multi:.2f} s")

    # Calculate Break-Even Solves
    break_even_ftcs = None
    break_even_adi = None
    if train_time_single and train_time_single > 0 and pinn_single_stats:
        t_infer = pinn_single_stats['mean']
        if ftcs_stats['mean'] > t_infer:
            break_even_ftcs = train_time_single / (ftcs_stats['mean'] - t_infer)
        if adi_stats['mean'] > t_infer:
            break_even_adi = train_time_single / (adi_stats['mean'] - t_infer)

    print("\n" + "=" * 90)
    print("  RUNTIME BENCHMARK SUMMARY TABLE (N=32, 32,768 nodes, t=500s)")
    print("=" * 90)
    print(f"{'Method':<20s} | {'Mean (s)':<10s} | {'Std (s)':<10s} | {'Median (s)':<10s} | {'Min (s)':<10s} | {'Max (s)':<10s} | {'Rel L2 (%)':<10s}")
    print("-" * 90)
    print(f"{'FTCS (Explicit)':<20s} | {ftcs_stats['mean']:<10.4f} | {ftcs_stats['std']:<10.4f} | {ftcs_stats['median']:<10.4f} | {ftcs_stats['min']:<10.4f} | {ftcs_stats['max']:<10.4f} | {err_ftcs_l2*100:<10.4f}")
    print(f"{'Douglas-Gunn ADI':<20s} | {adi_stats['mean']:<10.4f} | {adi_stats['std']:<10.4f} | {adi_stats['median']:<10.4f} | {adi_stats['min']:<10.4f} | {adi_stats['max']:<10.4f} | {err_adi_l2*100:<10.4f}")
    if pinn_single_stats:
        print(f"{'PINN Inference':<20s} | {pinn_single_stats['mean']:<10.4f} | {pinn_single_stats['std']:<10.4f} | {pinn_single_stats['median']:<10.4f} | {pinn_single_stats['min']:<10.4f} | {pinn_single_stats['max']:<10.4f} | {err_pinn_single_l2*100:<10.4f}")
    print("=" * 90)
    if break_even_ftcs:
        print(f"Amortization Break-Even vs FTCS: {break_even_ftcs:.1f} evaluations")
    if break_even_adi:
        print(f"Amortization Break-Even vs ADI:  {break_even_adi:.1f} evaluations")
    print("=" * 90)

    # Save to JSON
    json_path = os.path.join(output_dir, 'runtime_benchmark.json')
    data_out = {
        'environment': env_info,
        'configuration': {
            'L': L, 'N': N, 't_end': t_end, 'alpha': alpha,
            'FTCS': {'r_target': ftcs_stats['r_target'], 'r_actual': ftcs_stats['r_actual'],
                     'dt': ftcs_stats['dt'], 'num_steps': ftcs_stats['num_steps']},
            'ADI': {'r_target': adi_stats['r_target'], 'r_actual': adi_stats['r_actual'],
                    'dt': adi_stats['dt'], 'num_steps': adi_stats['num_steps']},
        },
        'results': {
            'FTCS': {
                'times': ftcs_stats['times'],
                'mean': ftcs_stats['mean'],
                'std': ftcs_stats['std'],
                'median': ftcs_stats['median'],
                'min': ftcs_stats['min'],
                'max': ftcs_stats['max'],
                'rel_l2_pct': float(err_ftcs_l2 * 100),
            },
            'ADI': {
                'times': adi_stats['times'],
                'mean': adi_stats['mean'],
                'std': adi_stats['std'],
                'median': adi_stats['median'],
                'min': adi_stats['min'],
                'max': adi_stats['max'],
                'rel_l2_pct': float(err_adi_l2 * 100),
            },
        },
        'break_even': {
            'ftcs_evaluations': break_even_ftcs,
            'adi_evaluations': break_even_adi,
        }
    }
    if pinn_single_stats:
        data_out['results']['PINN_single_mode'] = {
            'times': pinn_single_stats['times'],
            'mean': pinn_single_stats['mean'],
            'std': pinn_single_stats['std'],
            'median': pinn_single_stats['median'],
            'min': pinn_single_stats['min'],
            'max': pinn_single_stats['max'],
            'per_point_latency_us': pinn_single_stats['per_point_latency_us'],
            'rel_l2_pct': float(err_pinn_single_l2 * 100),
            'training_time_s': train_time_single,
        }
    if pinn_multi_stats:
        data_out['results']['PINN_multi_mode'] = {
            'times': pinn_multi_stats['times'],
            'mean': pinn_multi_stats['mean'],
            'std': pinn_multi_stats['std'],
            'median': pinn_multi_stats['median'],
            'min': pinn_multi_stats['min'],
            'max': pinn_multi_stats['max'],
            'per_point_latency_us': pinn_multi_stats['per_point_latency_us'],
            'rel_l2_pct': float(err_pinn_multi_l2 * 100),
            'training_time_s': train_time_multi,
        }

    with open(json_path, 'w') as f:
        json.dump(data_out, f, indent=2)
    print(f"\nSaved machine-readable runtime benchmark to: {json_path}")


if __name__ == '__main__':
    run_benchmark()
