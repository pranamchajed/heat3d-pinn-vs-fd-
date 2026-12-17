"""
Stage 9: PINN Temporal Scaling Controlled Ablation Experiment.
==============================================================
Investigates whether temporal scaling improves PINN training, separating
the effect of input coordinate normalization from PDE residual magnitude scaling.

Evaluates three controlled experimental arms:
  Arm 1 (Normalized Time):
      t_tilde in [0, 1], residual = dT/dt_tilde - gamma * Lap(T), where gamma = alpha * t_end / L^2.
  Arm 2 (Raw Physical Time):
      t in [0, t_end], residual = dT/dt - alpha * Lap(T) (unscaled physical units).
  Arm 3 (Raw Time with Rescaled Residual):
      t in [0, t_end], residual = t_end * (dT/dt - alpha * Lap(T)) = t_end * dT/dt - gamma * Lap(T)
      (matches the loss gradient magnitude of Arm 1 while keeping raw unnormalized time inputs).

All arms use matched architectures, Adam (1500 epochs) + L-BFGS (100 iters),
identical collocation clouds, and matched random seeds (42, 123, 789).
Saves results to outputs/v2_ablation/.
"""
import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pinn.model import HeatPINN
from pinn.sampler import PINNSampler
from pinn.loss import compute_ic_loss, compute_bc_loss
from pinn.evaluate import evaluate_pinn_grid
from solver_3d.utils import create_grid, l2_error, get_environment_metadata
from solver_3d.analytical_3d import analytical_single_mode_3d


def compute_pde_loss_custom(model, interior_pts, alpha, scale_factor=1.0):
    """Compute PDE residual with optional overall scaling factor."""
    if not interior_pts.requires_grad:
        interior_pts.requires_grad_(True)
        
    T_hat = model(interior_pts)
    
    grad_T = torch.autograd.grad(
        outputs=T_hat,
        inputs=interior_pts,
        grad_outputs=torch.ones_like(T_hat),
        create_graph=True,
        retain_graph=True
    )[0]
    
    dT_dx = grad_T[:, 0:1]
    dT_dy = grad_T[:, 1:2]
    dT_dz = grad_T[:, 2:3]
    dT_dt = grad_T[:, 3:4]
    
    d2T_dx2 = torch.autograd.grad(
        outputs=dT_dx,
        inputs=interior_pts,
        grad_outputs=torch.ones_like(dT_dx),
        create_graph=True,
        retain_graph=True
    )[0][:, 0:1]
    
    d2T_dy2 = torch.autograd.grad(
        outputs=dT_dy,
        inputs=interior_pts,
        grad_outputs=torch.ones_like(dT_dy),
        create_graph=True,
        retain_graph=True
    )[0][:, 1:2]
    
    d2T_dz2 = torch.autograd.grad(
        outputs=dT_dz,
        inputs=interior_pts,
        grad_outputs=torch.ones_like(dT_dz),
        create_graph=True,
        retain_graph=True
    )[0][:, 2:3]
    
    # Base physical residual: dT/dt - alpha * Lap(T)
    # Scaled by scale_factor
    residual = scale_factor * (dT_dt - alpha * (d2T_dx2 + d2T_dy2 + d2T_dz2))
    return torch.mean(residual**2)


def train_ablation_arm(arm_name, seed, L=1.0, t_end=500.0, alpha=1.0e-4,
                       adam_epochs=1500, lbfgs_iters=100, device='cpu'):
    """Train single PINN ablation arm under controlled seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    gamma = alpha * t_end / (L**2)

    # Configure Arm parameters
    if arm_name == 'normalized_time':
        # Arm 1: t in [0, 1], effective diffusivity gamma
        sampler_t_max = 1.0
        eff_alpha = gamma
        res_scale = 1.0
        norm_eval = True
    elif arm_name == 'raw_time_physical':
        # Arm 2: t in [0, 500], raw alpha
        sampler_t_max = t_end
        eff_alpha = alpha
        res_scale = 1.0
        norm_eval = False
    elif arm_name == 'raw_time_rescaled':
        # Arm 3: t in [0, 500], residual scaled by t_end
        sampler_t_max = t_end
        eff_alpha = alpha
        res_scale = t_end
        norm_eval = False
    else:
        raise ValueError(f"Unknown arm: {arm_name}")

    sampler = PINNSampler(L, sampler_t_max, device)

    model = HeatPINN(hidden_layers=4, hidden_units=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)

    lambda_pde = 1.0
    lambda_ic = 10.0
    lambda_bc = 10.0

    interior = sampler.sample_interior(4000)
    boundary_data = sampler.sample_boundary(400)
    ic_pts = sampler.sample_initial(1000)

    loss_history = []
    pde_history = []
    ic_history = []
    bc_history = []

    t_start = time.perf_counter()

    bc_dict = {'x_min': 0.0, 'x_max': 0.0, 'y_min': 0.0, 'y_max': 0.0, 'z_min': 0.0, 'z_max': 0.0}

    # --- Phase 1: Adam ---
    for epoch in range(1, adam_epochs + 1):
        if epoch % 500 == 0:
            interior = sampler.sample_interior(4000)
            boundary_data = sampler.sample_boundary(400)
            ic_pts = sampler.sample_initial(1000)

        optimizer.zero_grad()
        loss_pde = compute_pde_loss_custom(model, interior, eff_alpha, scale_factor=res_scale)
        loss_ic = compute_ic_loss(model, ic_pts, 'sin_mode', L=L)
        loss_bc = compute_bc_loss(model, boundary_data, bc_dict)

        total_loss = lambda_pde * loss_pde + lambda_ic * loss_ic + lambda_bc * loss_bc
        total_loss.backward()
        optimizer.step()

        if epoch % 100 == 0 or epoch == adam_epochs:
            loss_history.append(float(total_loss.item()))
            pde_history.append(float(loss_pde.item()))
            ic_history.append(float(loss_ic.item()))
            bc_history.append(float(loss_bc.item()))

    # --- Phase 2: L-BFGS ---
    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        max_iter=lbfgs_iters,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        history_size=50
    )

    def closure():
        lbfgs.zero_grad()
        lp = compute_pde_loss_custom(model, interior, eff_alpha, scale_factor=res_scale)
        li = compute_ic_loss(model, ic_pts, 'sin_mode', L=L)
        lb = compute_bc_loss(model, boundary_data, bc_dict)
        tl = lambda_pde * lp + lambda_ic * li + lambda_bc * lb
        tl.backward()
        return tl

    lbfgs.step(closure)
    train_time = time.perf_counter() - t_start

    # Final loss evaluation
    model.eval()
    final_pde = float(compute_pde_loss_custom(model, interior, eff_alpha, scale_factor=res_scale).detach().item())
    with torch.no_grad():
        final_ic = float(compute_ic_loss(model, ic_pts, 'sin_mode', L=L).item())
        final_bc = float(compute_bc_loss(model, boundary_data, bc_dict).item())
        final_tot = lambda_pde * final_pde + lambda_ic * final_ic + lambda_bc * final_bc

    # Accuracy on N=32 grid
    N = 32
    x, y, z, _, _, _ = create_grid(L, N, N, N)
    interior_slice = (slice(1, -1), slice(1, -1), slice(1, -1))
    T_exact = analytical_single_mode_3d(x, y, z, t_end, alpha, L)[interior_slice]

    T_pred = evaluate_pinn_grid(model, t_end, L, N, N, N, device=device,
                                t_end=t_end, normalized_time=norm_eval)[interior_slice]
    rel_l2 = float(l2_error(T_pred, T_exact))

    return {
        'arm': arm_name,
        'seed': seed,
        'train_time_s': train_time,
        'final_total_loss': final_tot,
        'final_pde_loss': final_pde,
        'final_ic_loss': final_ic,
        'final_bc_loss': final_bc,
        'rel_l2_pct': rel_l2 * 100.0,
        'loss_history': loss_history,
        'pde_history': pde_history,
    }


def run_ablation(output_dir=None):
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'v2_ablation')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 95)
    print("  STAGE 9: PINN TEMPORAL SCALING CONTROLLED ABLATION")
    print("=" * 95)

    arms = ['normalized_time', 'raw_time_physical', 'raw_time_rescaled']
    seeds = [42, 123, 789]

    results_by_arm = {arm: [] for arm in arms}

    for arm in arms:
        print(f"\nEvaluating Arm: {arm}")
        for s in seeds:
            print(f"  Running seed {s}...", end=" ", flush=True)
            res = train_ablation_arm(arm, s)
            results_by_arm[arm].append(res)
            print(f"Done in {res['train_time_s']:.1f}s | Final Loss: {res['final_total_loss']:.4e} | Rel L2: {res['rel_l2_pct']:.4f}%")

    # Aggregate statistics
    print("\n" + "=" * 95)
    print("  ABLATION RESULTS SUMMARY (3 Matched Seeds: 42, 123, 789)")
    print("=" * 95)
    print(f"{'Experimental Arm':<28s} | {'Rel L2 Mean ± Std (%)':<24s} | {'Final Loss (Mean)':<18s} | {'Train Time (s)':<14s}")
    print("-" * 95)

    summary_data = {}
    for arm in arms:
        l2_vals = [r['rel_l2_pct'] for r in results_by_arm[arm]]
        loss_vals = [r['final_total_loss'] for r in results_by_arm[arm]]
        time_vals = [r['train_time_s'] for r in results_by_arm[arm]]

        mean_l2 = float(np.mean(l2_vals))
        std_l2 = float(np.std(l2_vals))
        mean_loss = float(np.mean(loss_vals))
        mean_time = float(np.mean(time_vals))

        summary_data[arm] = {
            'l2_mean_pct': mean_l2,
            'l2_std_pct': std_l2,
            'loss_mean': mean_loss,
            'train_time_mean_s': mean_time,
            'runs': [{k: v for k, v in r.items() if not k.endswith('_history')} for r in results_by_arm[arm]],
        }
        print(f"{arm:<28s} | {mean_l2:8.4f} ± {std_l2:<14.4f} | {mean_loss:<18.4e} | {mean_time:<14.1f}")
    print("=" * 95)

    # Save summary to JSON
    json_path = os.path.join(output_dir, 'time_scaling_ablation_summary.json')
    with open(json_path, 'w') as f:
        json.dump({
            'summary': summary_data,
            'environment': get_environment_metadata(),
        }, f, indent=2)

    print(f"\nSaved ablation summary to: {json_path}")


if __name__ == '__main__':
    run_ablation()
