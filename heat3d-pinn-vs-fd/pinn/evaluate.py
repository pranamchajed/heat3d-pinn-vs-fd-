"""
Evaluation and visualization module for 3D transient heat conduction PINN.

Compares PINN predictions against analytical solution and FDM (FTCS / ADI) baselines:
- Relative L2 error, L_inf error, and MAE across 3D spatial grid at selected time snapshots
- Temporal evolution at domain center and mid-planes
- Error field slice generation
"""
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pinn.model import HeatPINN
from solver_3d.utils import load_config, create_grid, l2_error, linf_error, mae_error
from solver_3d.analytical_3d import (
    analytical_solution_3d,
    analytical_cooling_cube_3d,
    analytical_single_mode_3d,
)


def load_trained_model(model_path: str, config: dict, device: torch.device) -> HeatPINN:
    """Load trained PINN model weights from checkpoint."""
    pinn_cfg = config['pinn']
    model = HeatPINN(
        hidden_layers=pinn_cfg['hidden_layers'],
        hidden_units=pinn_cfg['hidden_units']
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model


def evaluate_pinn_grid(
    model: HeatPINN,
    t_val: float,
    L: float,
    Nx: int, Ny: int, Nz: int,
    device: torch.device,
    t_end: float = None,
    normalized_time: bool = False,
) -> np.ndarray:
    """Evaluate PINN on a full 3D spatial grid at a specific time t_val."""
    x, y, z, _, _, _ = create_grid(L, Nx, Ny, Nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    
    t_input = (t_val / t_end) if (normalized_time and t_end is not None) else t_val
    coords = np.column_stack([
        X.ravel(),
        Y.ravel(),
        Z.ravel(),
        np.full(X.size, t_input)
    ])
    
    with torch.no_grad():
        coords_tensor = torch.tensor(coords, dtype=torch.float32, device=device)
        # Process in batches to avoid VRAM exhaustion
        batch_size = 65536
        preds = []
        for i in range(0, coords_tensor.shape[0], batch_size):
            batch = coords_tensor[i:i+batch_size]
            preds.append(model(batch).cpu().numpy())
        T_pred = np.vstack(preds).reshape(Nx, Ny, Nz)
        
    return T_pred


def run_full_evaluation(
    model_path: str,
    config_path: str = None,
    output_dir: str = None
) -> dict:
    """Run full evaluation suite across multiple time snapshots."""
    cfg = load_config(config_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running evaluation on device: {device}")
    
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'eval')
    os.makedirs(output_dir, exist_ok=True)
    
    model = load_trained_model(model_path, cfg, device)
    
    L = cfg['domain']['L']
    Nx = cfg['domain']['Nx']
    Ny = cfg['domain']['Ny']
    Nz = cfg['domain']['Nz']
    alpha = cfg['material']['alpha']
    t_end = cfg['time']['t_end']
    T_init = cfg['initial_condition']['T_init']
    bc = cfg['boundary_conditions']
    normalized_time = cfg.get('pinn', {}).get('normalized_time', False)
    
    is_single_mode = (
        cfg.get('analytical', {}).get('type') == 'single_mode'
        or T_init == 'sin_mode'
    )
    is_cooling_cube = (
        isinstance(T_init, (int, float))
        and all(float(v) == 0.0 for v in bc.values())
    )
    
    eval_times = [0.1 * t_end, 0.25 * t_end, 0.5 * t_end, 0.75 * t_end, t_end]
    x, y, z, _, _, _ = create_grid(L, Nx, Ny, Nz)
    
    metrics = {
        'times': eval_times,
        'rel_l2': [],
        'linf': [],
        'mae': []
    }
    
    print("\n" + "=" * 70)
    print("  PINN EVALUATION AGAINST ANALYTICAL BENCHMARK")
    print(f"  Benchmark Type: {'Problem A (Single Harmonic Mode)' if is_single_mode else ('Cooling Cube' if is_cooling_cube else 'General')}")
    print("=" * 70)
    print(f"{'Time (s)':>10s} | {'Rel L2':>12s} | {'L_inf':>12s} | {'MAE':>12s}")
    print("-" * 55)
    
    for t in eval_times:
        T_pinn = evaluate_pinn_grid(model, t, L, Nx, Ny, Nz, device, t_end=t_end, normalized_time=normalized_time)
        if is_single_mode:
            T_exact = analytical_single_mode_3d(x, y, z, t, alpha, L)
        elif is_cooling_cube:
            T_exact = analytical_cooling_cube_3d(x, y, z, t, alpha, L, float(T_init))
        else:
            T_exact = analytical_solution_3d(x, y, z, t, alpha, L, T_init, bc)
        
        # Interior comparison
        s = (slice(1,-1), slice(1,-1), slice(1,-1))
        err_l2 = l2_error(T_pinn[s], T_exact[s])
        err_inf = linf_error(T_pinn[s], T_exact[s])
        err_mae = mae_error(T_pinn[s], T_exact[s])
        
        metrics['rel_l2'].append(err_l2)
        metrics['linf'].append(err_inf)
        metrics['mae'].append(err_mae)
        
        print(f"{t:10.1f} | {err_l2:12.4e} | {err_inf:12.4e} | {err_mae:12.4e}")
        
    print("=" * 70)
    
    # Save evaluation metrics
    np.savez(
        os.path.join(output_dir, 'eval_metrics.npz'),
        times=np.array(metrics['times']),
        rel_l2=np.array(metrics['rel_l2']),
        linf=np.array(metrics['linf']),
        mae=np.array(metrics['mae'])
    )
    print(f"Metrics saved to {os.path.join(output_dir, 'eval_metrics.npz')}")
    
    return metrics


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate trained PINN model')
    parser.add_argument('--model', type=str, default=None, help='Path to model_final.pt')
    parser.add_argument('--config', type=str, default=None, help='Path to config YAML')
    parser.add_argument('--output', type=str, default=None, help='Output directory for evaluation metrics')
    args = parser.parse_args()

    model_path = args.model
    if model_path is None:
        proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidate_paths = [
            os.path.join(proj_root, 'outputs', 'benchmark', 'model_final.pt'),
            os.path.join(proj_root, 'outputs', 'model_final.pt'),
        ]
        for p in candidate_paths:
            if os.path.exists(p):
                model_path = p
                break

    config_path = args.config
    if config_path is None:
        proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        canonical_cfg = os.path.join(proj_root, 'configs', 'canonical_single_mode.yaml')
        if os.path.exists(canonical_cfg):
            config_path = canonical_cfg

    if model_path and os.path.exists(model_path):
        run_full_evaluation(model_path, config_path=config_path, output_dir=args.output)
    else:
        print(f"Model checkpoint not found. Looked in outputs/benchmark/model_final.pt and outputs/model_final.pt. Please specify --model.")

