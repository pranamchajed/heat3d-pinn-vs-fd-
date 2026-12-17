"""
PINN training script for 3D transient heat conduction.

Training strategy:
    Phase 1: Adam optimizer (lr=1e-3, 15,000 epochs)
    Phase 2: L-BFGS optimizer (2,000 iterations, fine-tuning)

Points are resampled every resample_every epochs to prevent
overfitting to a fixed collocation cloud.
"""
import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pinn.model import HeatPINN
from pinn.sampler import PINNSampler
from pinn.loss import compute_pde_loss, compute_ic_loss, compute_bc_loss

try:
    from solver_3d.utils import load_config
except ImportError:
    import yaml
    def load_config(path=None):
        if path is None:
            path = os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), 'configs', 'default.yaml')
        with open(path) as f:
            return yaml.safe_load(f)


def train(config_path: str = None, output_dir: str = None):
    """Run the full PINN training pipeline."""
    cfg = load_config(config_path)

    # --- Device ---
    if torch.cuda.is_available():
        try:
            test_tensor = torch.zeros(1, device='cuda')
            device = torch.device('cuda')
        except Exception as e:
            print(f"CUDA device detected but kernel launch failed ({e}). Falling back to CPU.")
            device = torch.device('cpu')
    else:
        device = torch.device('cpu')
    print(f"Active compute device: {device}")

    # --- Reproducibility Seed ---
    seed = cfg.get('pinn', {}).get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # --- Unpack config ---
    L = cfg['domain']['L']
    t_end = cfg['time']['t_end']
    alpha = cfg['material']['alpha']
    T_init = cfg['initial_condition']['T_init']
    bc = cfg['boundary_conditions']

    pinn_cfg = cfg['pinn']
    n_collocation = pinn_cfg['n_collocation']
    n_bc_per_face = pinn_cfg['n_boundary_per_face']
    n_ic = pinn_cfg['n_initial']
    adam_epochs = pinn_cfg['adam_epochs']
    adam_lr = pinn_cfg['adam_lr']
    lbfgs_iters = pinn_cfg['lbfgs_iterations']
    lambda_pde = pinn_cfg['lambda_pde']
    lambda_ic = pinn_cfg['lambda_ic']
    lambda_bc = pinn_cfg['lambda_bc']
    ckpt_every = pinn_cfg['checkpoint_every']
    resample_every = pinn_cfg.get('resample_every', 2000)

    # Time normalization for dimensionless PINN training
    normalized_time = pinn_cfg.get('normalized_time', False)
    eff_alpha = (alpha * t_end / (L**2)) if normalized_time else alpha
    sampler_t_max = 1.0 if normalized_time else t_end
    if normalized_time:
        print(f"Time normalization active: t_tilde in [0, 1], effective diffusivity gamma = {eff_alpha:.6e}")

    # --- Output directory ---
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), 'outputs')
    os.makedirs(output_dir, exist_ok=True)

    # --- Model ---
    model = HeatPINN(
        hidden_layers=pinn_cfg['hidden_layers'],
        hidden_units=pinn_cfg['hidden_units'],
    ).to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters())} parameters")

    # --- Sampler ---
    sampler = PINNSampler(L, sampler_t_max, device)

    # --- Initial sampling ---
    interior_pts = sampler.sample_interior(n_collocation)
    boundary_data = sampler.sample_boundary(n_bc_per_face)
    ic_pts = sampler.sample_initial(n_ic)

    # --- Training history ---
    history = {'epoch': [], 'loss': [], 'pde': [], 'ic': [], 'bc': []}

    # ============================
    # Phase 1: Adam
    # ============================
    print(f"\n{'='*50}")
    print(f"Phase 1: Adam  |  lr={adam_lr}  |  {adam_epochs} epochs")
    print(f"{'='*50}")

    optimizer = torch.optim.Adam(model.parameters(), lr=adam_lr)
    use_cuda = (device.type == 'cuda')
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)

    wall_start = time.perf_counter()
    for epoch in range(1, adam_epochs + 1):
        model.train()
        optimizer.zero_grad()

        # Resample periodically
        if epoch > 1 and epoch % resample_every == 0:
            interior_pts = sampler.sample_interior(n_collocation)
            boundary_data = sampler.sample_boundary(n_bc_per_face)
            ic_pts = sampler.sample_initial(n_ic)
            print(f"  [Epoch {epoch}] Resampled collocation points.", flush=True)

        with torch.cuda.amp.autocast(enabled=use_cuda):
            l_pde = compute_pde_loss(model, interior_pts, eff_alpha)
            l_ic = compute_ic_loss(model, ic_pts, T_init, L=L)
            l_bc = compute_bc_loss(model, boundary_data, bc)
            loss = lambda_pde * l_pde + lambda_ic * l_ic + lambda_bc * l_bc

        if use_cuda:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # Log
        if epoch % 100 == 0 or epoch == 1:
            history['epoch'].append(epoch)
            history['loss'].append(loss.item())
            history['pde'].append(l_pde.item())
            history['ic'].append(l_ic.item())
            history['bc'].append(l_bc.item())

        if epoch % 500 == 0 or epoch == 1:
            print(f"  Epoch {epoch:5d}/{adam_epochs} | Loss: {loss.item():.4e} | "
                  f"PDE: {l_pde.item():.4e} | IC: {l_ic.item():.4e} | "
                  f"BC: {l_bc.item():.4e}")

        # Checkpoint
        if epoch % ckpt_every == 0:
            ckpt_path = os.path.join(output_dir, f'checkpoint_adam_{epoch}.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
                'history': history,
            }, ckpt_path)

    adam_time = time.perf_counter() - wall_start
    print(f"\nAdam phase complete. Wall time: {adam_time:.1f}s")

    # ============================
    # Phase 2: L-BFGS
    # ============================
    print(f"\n{'='*50}")
    print(f"Phase 2: L-BFGS  |  {lbfgs_iters} iterations")
    print(f"{'='*50}")

    # Fresh sample for L-BFGS (fixed points — no resampling during L-BFGS)
    interior_pts = sampler.sample_interior(n_collocation)
    boundary_data = sampler.sample_boundary(n_bc_per_face)
    ic_pts = sampler.sample_initial(n_ic)

    lbfgs_optimizer = torch.optim.LBFGS(
        model.parameters(),
        max_iter=1,
        history_size=50,
        line_search_fn='strong_wolfe',
    )

    lbfgs_step = [0]

    wall_start_lbfgs = time.perf_counter()
    for iteration in range(1, lbfgs_iters + 1):
        def closure():
            lbfgs_optimizer.zero_grad()
            l_pde = compute_pde_loss(model, interior_pts, eff_alpha)
            l_ic = compute_ic_loss(model, ic_pts, T_init, L=L)
            l_bc = compute_bc_loss(model, boundary_data, bc)
            loss = lambda_pde * l_pde + lambda_ic * l_ic + lambda_bc * l_bc
            loss.backward()
            lbfgs_step[0] += 1
            return loss

        lbfgs_optimizer.step(closure)

        if iteration % 100 == 0 or iteration == 1 or iteration == lbfgs_iters:
            l_pde = compute_pde_loss(model, interior_pts, eff_alpha)
            l_ic = compute_ic_loss(model, ic_pts, T_init, L=L)
            l_bc = compute_bc_loss(model, boundary_data, bc)
            loss = lambda_pde * l_pde + lambda_ic * l_ic + lambda_bc * l_bc

            history['epoch'].append(adam_epochs + iteration)
            history['loss'].append(loss.item())
            history['pde'].append(l_pde.item())
            history['ic'].append(l_ic.item())
            history['bc'].append(l_bc.item())

            print(f"  L-BFGS iter {iteration:4d}/{lbfgs_iters} | Loss: {loss.item():.4e} | "
                  f"PDE: {l_pde.item():.4e} | IC: {l_ic.item():.4e} | "
                  f"BC: {l_bc.item():.4e}", flush=True)

    lbfgs_time = time.perf_counter() - wall_start_lbfgs
    print(f"\nL-BFGS phase complete. Wall time: {lbfgs_time:.1f}s")

    # ============================
    # Save final model + history
    # ============================
    final_path = os.path.join(output_dir, 'model_final.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': history,
        'config': cfg,
        'adam_time': adam_time,
        'lbfgs_time': lbfgs_time,
    }, final_path)
    print(f"\nFinal model saved to: {final_path}")

    # Save history as numpy
    np.savez(
        os.path.join(output_dir, 'training_history.npz'),
        epoch=np.array(history['epoch']),
        loss=np.array(history['loss']),
        pde=np.array(history['pde']),
        ic=np.array(history['ic']),
        bc=np.array(history['bc']),
    )
    print(f"Training history saved to: {os.path.join(output_dir, 'training_history.npz')}")

    total_time = adam_time + lbfgs_time
    print(f"\nTotal training time: {total_time:.1f}s ({total_time/60:.1f} min)")

    return model, history


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train PINN for 3D heat conduction')
    parser.add_argument('--config', type=str, default=None, help='Path to config YAML')
    parser.add_argument('--output', type=str, default=None, help='Output directory')
    args = parser.parse_args()

    train(config_path=args.config, output_dir=args.output)
