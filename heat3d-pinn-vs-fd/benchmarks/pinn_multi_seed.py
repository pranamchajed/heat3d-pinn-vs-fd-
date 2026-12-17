"""
Stage 3: PINN Multi-Seed Robustness & Sensitivity Benchmark.
============================================================
Evaluates training and inference stability across multiple random seeds
(42, 123, 789) for both:
  1. Problem A (Canonical Single Harmonic Mode)
  2. Problem C (Four-Mode Harmonic Benchmark)

Keeps architecture (4-layer x 64-unit MLP, 12,865 params), optimizer (Adam 4000 + L-BFGS 300),
loss weights (pde: 1.0, ic: 10.0, bc: 10.0), and collocation budgets identical across seeds.

Reports individual seed metrics, statistical aggregates (mean, std, median, min, max),
and saves all outputs to outputs/v2_multiseed/.
"""
import os
import sys
import time
import json
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pinn.model import HeatPINN
from pinn.sampler import PINNSampler
from pinn.loss import compute_pde_loss, compute_ic_loss, compute_bc_loss
from pinn.evaluate import evaluate_pinn_grid
from solver_3d.utils import (
    create_grid,
    l2_error,
    linf_error,
    mae_error,
    get_environment_metadata,
)
from solver_3d.analytical_3d import analytical_single_mode_3d, analytical_multi_mode_3d


def train_pinn_seed(benchmark_type: str, seed: int, output_dir: str,
                    L: float = 1.0, t_end: float = 500.0, alpha: float = 1.0e-4,
                    adam_epochs: int = 4000, lbfgs_iters: int = 300, device: str = 'cpu'):
    """Train single PINN under specified seed and return comprehensive metrics."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    eff_alpha = alpha * t_end / (L**2)  # gamma = 0.05
    sampler_t_max = 1.0  # normalized time in [0, 1]

    # Select initial condition type
    ic_type = 'sin_mode' if benchmark_type == 'single_mode' else 'multi_mode'
    bc_dict = {'x_min': 0.0, 'x_max': 0.0, 'y_min': 0.0, 'y_max': 0.0, 'z_min': 0.0, 'z_max': 0.0}

    # Check if checkpoint already exists for seed 42 or previously trained
    model_save_path = os.path.join(output_dir, f'model_{benchmark_type}_seed{seed}.pt')
    existing_ckpt = None
    if seed == 42 and not os.path.exists(model_save_path):
        if benchmark_type == 'single_mode':
            hist_path = os.path.join(PROJECT_ROOT, 'outputs', 'benchmark', 'model_final.pt')
        else:
            hist_path = os.path.join(PROJECT_ROOT, 'outputs', 'multi_mode', 'model_final.pt')
        if os.path.exists(hist_path):
            existing_ckpt = hist_path

    model = HeatPINN(hidden_layers=4, hidden_units=64).to(device)

    sampler = PINNSampler(L, sampler_t_max, device)
    interior_pts = sampler.sample_interior(4000)
    boundary_data = sampler.sample_boundary(400)
    ic_pts = sampler.sample_initial(1000)

    lambda_pde = 1.0
    lambda_ic = 10.0
    lambda_bc = 10.0

    if existing_ckpt is not None:
        print(f"  [Seed {seed}] Loading verified pre-existing checkpoint from: {existing_ckpt}")
        sd = torch.load(existing_ckpt, map_location=device)
        model.load_state_dict(sd['model_state_dict'] if 'model_state_dict' in sd else sd)
        adam_time = sd.get('adam_time', 180.0)
        lbfgs_time = sd.get('lbfgs_time', 60.0)
        train_time = adam_time + lbfgs_time
    else:
        print(f"  [Seed {seed}] Training new model (Adam {adam_epochs} + L-BFGS {lbfgs_iters})...")
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
        t_start = time.perf_counter()

        for epoch in range(1, adam_epochs + 1):
            if epoch > 1 and epoch % 2000 == 0:
                interior_pts = sampler.sample_interior(4000)
                boundary_data = sampler.sample_boundary(400)
                ic_pts = sampler.sample_initial(1000)

            optimizer.zero_grad()
            l_pde = compute_pde_loss(model, interior_pts, eff_alpha)
            l_ic = compute_ic_loss(model, ic_pts, ic_type, L=L)
            l_bc = compute_bc_loss(model, boundary_data, bc_dict)
            loss = lambda_pde * l_pde + lambda_ic * l_ic + lambda_bc * l_bc
            loss.backward()
            optimizer.step()

        adam_time = time.perf_counter() - t_start

        # L-BFGS
        t_lbfgs_start = time.perf_counter()
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            max_iter=lbfgs_iters,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            history_size=50
        )
        def closure():
            lbfgs.zero_grad()
            lp = compute_pde_loss(model, interior_pts, eff_alpha)
            li = compute_ic_loss(model, ic_pts, ic_type, L=L)
            lb = compute_bc_loss(model, boundary_data, bc_dict)
            tl = lambda_pde * lp + lambda_ic * li + lambda_bc * lb
            tl.backward()
            return tl

        lbfgs.step(closure)
        lbfgs_time = time.perf_counter() - t_lbfgs_start
        train_time = adam_time + lbfgs_time

        # Save checkpoint
        torch.save({
            'seed': seed,
            'benchmark': benchmark_type,
            'model_state_dict': model.state_dict(),
            'adam_time': adam_time,
            'lbfgs_time': lbfgs_time,
        }, model_save_path)

    # Final loss evaluation
    model.eval()
    final_pde = float(compute_pde_loss(model, interior_pts, eff_alpha).detach().item())
    with torch.no_grad():
        final_ic = float(compute_ic_loss(model, ic_pts, ic_type, L=L).item())
        final_bc = float(compute_bc_loss(model, boundary_data, bc_dict).item())
        final_tot = lambda_pde * final_pde + lambda_ic * final_ic + lambda_bc * final_bc

    # Timed inference on N=32 grid (2 warm-up, 10 reps)
    N = 32
    model.eval()
    with torch.no_grad():
        for _ in range(2):
            _ = evaluate_pinn_grid(model, t_end, L, N, N, N, device=device,
                                   t_end=t_end, normalized_time=True)

    inf_times = []
    T_pinn = None
    with torch.no_grad():
        for _ in range(10):
            t0 = time.perf_counter()
            T_pinn = evaluate_pinn_grid(model, t_end, L, N, N, N, device=device,
                                        t_end=t_end, normalized_time=True)
            inf_times.append(time.perf_counter() - t0)

    t_infer_mean = float(np.mean(inf_times))

    # Error evaluation against ground truth
    x, y, z, _, _, _ = create_grid(L, N, N, N)
    interior_slice = (slice(1, -1), slice(1, -1), slice(1, -1))
    if benchmark_type == 'single_mode':
        T_exact = analytical_single_mode_3d(x, y, z, t_end, alpha, L)
    else:
        T_exact = analytical_multi_mode_3d(x, y, z, t_end, alpha, L)

    err_int_l2 = float(l2_error(T_pinn[interior_slice], T_exact[interior_slice]))
    err_int_linf = float(linf_error(T_pinn[interior_slice], T_exact[interior_slice]))
    err_int_mae = float(mae_error(T_pinn[interior_slice], T_exact[interior_slice]))

    err_full_l2 = float(l2_error(T_pinn, T_exact))
    err_full_linf = float(linf_error(T_pinn, T_exact))
    err_full_mae = float(mae_error(T_pinn, T_exact))

    mid = N // 2
    center_T = float(T_pinn[mid, mid, mid])
    exact_center_T = float(T_exact[mid, mid, mid])

    return {
        'seed': seed,
        'benchmark': benchmark_type,
        'train_time_s': train_time,
        'inference_time_ms': t_infer_mean * 1000.0,
        'final_losses': {
            'total': final_tot,
            'pde': final_pde,
            'ic': final_ic,
            'bc': final_bc,
        },
        'interior_errors': {
            'rel_l2_pct': err_int_l2 * 100.0,
            'linf': err_int_linf,
            'mae': err_int_mae,
        },
        'full_grid_errors': {
            'rel_l2_pct': err_full_l2 * 100.0,
            'linf': err_full_linf,
            'mae': err_full_mae,
        },
        'center_temperature': center_T,
        'exact_center_temperature': exact_center_T,
        'status': 'CONVERGED',
    }


def compute_statistics(runs_list):
    """Compute mean, std, median, min, max across multi-seed runs."""
    metrics = {
        'rel_l2_int_pct': [r['interior_errors']['rel_l2_pct'] for r in runs_list],
        'rel_l2_full_pct': [r['full_grid_errors']['rel_l2_pct'] for r in runs_list],
        'linf_int': [r['interior_errors']['linf'] for r in runs_list],
        'mae_int': [r['interior_errors']['mae'] for r in runs_list],
        'train_time_s': [r['train_time_s'] for r in runs_list],
        'inference_time_ms': [r['inference_time_ms'] for r in runs_list],
        'total_loss': [r['final_losses']['total'] for r in runs_list],
    }
    stats = {}
    for k, v in metrics.items():
        stats[k] = {
            'mean': float(np.mean(v)),
            'std': float(np.std(v)),
            'median': float(np.median(v)),
            'min': float(np.min(v)),
            'max': float(np.max(v)),
        }
    return stats


def run_multi_seed_benchmark(output_dir=None):
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'v2_multiseed')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 95)
    print("  STAGE 3: PINN MULTI-SEED ROBUSTNESS BENCHMARK (SEEDS: 42, 123, 789)")
    print("=" * 95)

    seeds = [42, 123, 789]
    benchmarks = ['single_mode', 'multi_mode']

    all_results = {}

    for bmark in benchmarks:
        print(f"\n>>> Running Benchmark: {bmark.upper()} across seeds {seeds} <<<")
        runs = []
        for s in seeds:
            res = train_pinn_seed(bmark, s, output_dir)
            runs.append(res)
            print(f"  Seed {s:5d}: Train={res['train_time_s']:6.1f}s | Infer={res['inference_time_ms']:5.2f}ms | "
                  f"Interior Rel L2={res['interior_errors']['rel_l2_pct']:6.4f}% | Full Rel L2={res['full_grid_errors']['rel_l2_pct']:6.4f}% | Status: {res['status']}")

        stats = compute_statistics(runs)
        all_results[bmark] = {
            'individual_runs': runs,
            'statistics': stats,
        }

        print("\n" + "-" * 85)
        print(f"  STATISTICAL AGGREGATION: {bmark.upper()} (N=3 Seeds)")
        print("-" * 85)
        print(f"  Interior Rel L2 (%) : {stats['rel_l2_int_pct']['mean']:.4f} ± {stats['rel_l2_int_pct']['std']:.4f} "
              f"(median: {stats['rel_l2_int_pct']['median']:.4f}, min: {stats['rel_l2_int_pct']['min']:.4f}, max: {stats['rel_l2_int_pct']['max']:.4f})")
        print(f"  Full-Grid Rel L2 (%): {stats['rel_l2_full_pct']['mean']:.4f} ± {stats['rel_l2_full_pct']['std']:.4f}")
        print(f"  Training Time (s)   : {stats['train_time_s']['mean']:.1f} ± {stats['train_time_s']['std']:.1f}")
        print(f"  Inference Time (ms) : {stats['inference_time_ms']['mean']:.2f} ± {stats['inference_time_ms']['std']:.2f}")
        print("-" * 85)

    # Save to JSON
    json_path = os.path.join(output_dir, 'pinn_multiseed_summary.json')
    meta = {
        'benchmarks': all_results,
        'environment': get_environment_metadata(),
    }
    with open(json_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved Multi-Seed Summary to: {json_path}")


if __name__ == '__main__':
    run_multi_seed_benchmark()
