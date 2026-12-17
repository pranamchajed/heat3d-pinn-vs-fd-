"""
1D Sanity Check and AMP Spike Test for PINN Heat Conduction.
Validates the autograd/loss machinery on a 1D bar before scaling to 3D.
Also tests whether torch.amp mixed precision is stable with create_graph=True.
"""
import torch
import torch.nn as nn
import numpy as np
from pyDOE2 import lhs
import time

# --- 1D Sampler ---
class PINNSampler1D:
    def __init__(self, L: float, t_max: float, device: torch.device):
        self.L = L
        self.t_max = t_max
        self.device = device

    def sample_interior(self, n_points: int) -> torch.Tensor:
        pts = lhs(2, samples=n_points)
        pts[:, 0] *= self.L
        pts[:, 1] *= self.t_max
        t_pts = torch.tensor(pts, dtype=torch.float32, device=self.device)
        t_pts.requires_grad_(True)
        return t_pts

    def sample_boundary(self, n_points_per_face: int):
        faces = [('x_min', 0.0), ('x_max', self.L)]
        boundary_data = []
        for face_name, fix_val in faces:
            t_vals = np.random.rand(n_points_per_face, 1) * self.t_max
            pts = np.hstack([np.full((n_points_per_face, 1), fix_val), t_vals])
            t_pts = torch.tensor(pts, dtype=torch.float32, device=self.device)
            t_pts.requires_grad_(True)
            boundary_data.append((face_name, t_pts))
        return boundary_data

    def sample_initial(self, n_points: int) -> torch.Tensor:
        x_pts = np.random.rand(n_points, 1) * self.L
        pts = np.hstack([x_pts, np.zeros((n_points, 1))])
        t_pts = torch.tensor(pts, dtype=torch.float32, device=self.device)
        t_pts.requires_grad_(True)
        return t_pts


# --- 1D Model ---
class HeatPINN1D(nn.Module):
    def __init__(self, hidden_layers=6, hidden_units=128):
        super().__init__()
        layers = [nn.Linear(2, hidden_units), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_units, hidden_units))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_units, 1))
        self.network = nn.Sequential(*layers)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.network(x)


# --- 1D Loss ---
def compute_pde_loss_1d(model, interior_pts, alpha):
    if not interior_pts.requires_grad:
        interior_pts.requires_grad_(True)

    T_hat = model(interior_pts)
    grad_T = torch.autograd.grad(
        outputs=T_hat, inputs=interior_pts,
        grad_outputs=torch.ones_like(T_hat),
        create_graph=True, retain_graph=True
    )[0]

    dT_dx = grad_T[:, 0:1]
    dT_dt = grad_T[:, 1:2]

    d2T_dx2 = torch.autograd.grad(
        outputs=dT_dx, inputs=interior_pts,
        grad_outputs=torch.ones_like(dT_dx),
        create_graph=True, retain_graph=True
    )[0][:, 0:1]

    residual = dT_dt - alpha * d2T_dx2
    return torch.mean(residual ** 2)


def compute_ic_loss_1d(model, ic_pts, T_init):
    return torch.mean((model(ic_pts) - T_init) ** 2)


def compute_bc_loss_1d(model, boundary_data, bc_config):
    loss_bc = 0.0
    for face_name, pts in boundary_data:
        loss_bc += torch.mean((model(pts) - bc_config[face_name]) ** 2)
    return loss_bc / len(boundary_data)


# --- 1D Analytical Solution ---
def analytical_1d(x_np, t_np, alpha, L, T_init, bc, n_terms=50):
    T_xmin, T_xmax = bc['x_min'], bc['x_max']
    T_ss = T_xmin + (T_xmax - T_xmin) * x_np / L

    T_transient = np.zeros_like(x_np)
    for n in range(1, n_terms + 1):
        c1 = (T_init - T_xmin) * (1 - np.cos(n * np.pi)) / (n * np.pi)
        c2 = -(T_xmax - T_xmin) * (-1) ** (n + 1) / (n * np.pi)
        b_n = 2 * (c1 + c2)
        decay = np.exp(-alpha * (n * np.pi / L) ** 2 * t_np)
        T_transient += b_n * np.sin(n * np.pi * x_np / L) * decay

    T_result = T_ss + T_transient

    if isinstance(t_np, np.ndarray):
        T_result[t_np == 0] = T_init
    elif t_np == 0:
        T_result = np.full_like(x_np, T_init)

    T_result[x_np == 0] = T_xmin
    T_result[x_np == L] = T_xmax
    return T_result


# --- Training function ---
def train_1d(use_amp: bool, epochs: int = 500,
             device_str='cuda' if torch.cuda.is_available() else 'cpu'):
    device = torch.device(device_str)
    print(f"  Device: {device}")

    L = 1.0
    t_max = 1000.0
    alpha = 1e-4
    T_init = 50.0
    bc_config = {'x_min': 100.0, 'x_max': 0.0}

    sampler = PINNSampler1D(L, t_max, device)
    interior_pts = sampler.sample_interior(2000)
    boundary_data = sampler.sample_boundary(200)
    ic_pts = sampler.sample_initial(400)

    model = HeatPINN1D().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # GradScaler — compatible with both PyTorch 1.x and 2.x
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and device.type == 'cuda'))

    history = {'pde': [], 'ic': [], 'bc': [], 'loss': []}
    nan_detected = False

    start_time = time.time()
    for epoch in range(epochs):
        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=(use_amp and device.type == 'cuda')):
            l_pde = compute_pde_loss_1d(model, interior_pts, alpha)
            l_ic = compute_ic_loss_1d(model, ic_pts, T_init)
            l_bc = compute_bc_loss_1d(model, boundary_data, bc_config)
            loss = l_pde + l_ic + l_bc

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"  [{'AMP' if use_amp else 'FP32'}] NaN/Inf detected at epoch {epoch+1}!")
            nan_detected = True
            break

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        history['pde'].append(l_pde.item())
        history['ic'].append(l_ic.item())
        history['bc'].append(l_bc.item())
        history['loss'].append(loss.item())

        if (epoch + 1) % 100 == 0:
            print(f"  [{'AMP' if use_amp else 'FP32'}] Epoch {epoch+1:4d}/{epochs} | "
                  f"Loss: {loss.item():.4e} | PDE: {l_pde.item():.4e} | "
                  f"IC: {l_ic.item():.4e} | BC: {l_bc.item():.4e}")

    wall_time = time.time() - start_time

    if nan_detected:
        return history, float('nan'), wall_time

    # Evaluate L2 error vs analytical at t=100s
    x_test = np.linspace(0, L, 100)
    t_test = np.full_like(x_test, 100.0)
    pts_test = np.column_stack([x_test, t_test])
    T_exact = analytical_1d(x_test, t_test, alpha, L, T_init, bc_config)

    model.eval()
    with torch.no_grad():
        pts_tensor = torch.tensor(pts_test, dtype=torch.float32, device=device)
        T_pred = model(pts_tensor).cpu().numpy().flatten()

    diff_norm = np.linalg.norm(T_pred - T_exact)
    exact_norm = np.linalg.norm(T_exact)
    l2_err = diff_norm / exact_norm if exact_norm > 1e-15 else diff_norm

    return history, l2_err, wall_time


# ====================================================================
if __name__ == '__main__':
    print("=" * 60)
    print("  1D SANITY CHECK AND AMP SPIKE TEST")
    print("=" * 60)

    # --- Run 1: FP32 (no AMP) ---
    print("\n[1/2] Running 500 epochs WITHOUT AMP (FP32)...")
    hist_fp32, l2_fp32, time_fp32 = train_1d(use_amp=False, epochs=500)

    # --- Run 2: AMP ---
    print("\n[2/2] Running 500 epochs WITH AMP (FP16 autocast)...")
    try:
        hist_amp, l2_amp, time_amp = train_1d(use_amp=True, epochs=500)
    except Exception as e:
        print(f"  AMP run failed with exception: {e}")
        hist_amp = {'loss': [float('nan')], 'pde': [float('nan')]}
        l2_amp = float('nan')
        time_amp = 0.0

    # --- Summary ---
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)

    fp32_pde_final = hist_fp32['pde'][-1] if hist_fp32['pde'] else float('nan')
    fp32_loss_final = hist_fp32['loss'][-1] if hist_fp32['loss'] else float('nan')
    amp_pde_final = hist_amp['pde'][-1] if hist_amp['pde'] else float('nan')
    amp_loss_final = hist_amp['loss'][-1] if hist_amp['loss'] else float('nan')

    print(f"  FP32 | Final PDE: {fp32_pde_final:.4e} | Total Loss: {fp32_loss_final:.4e} | "
          f"L2 err (t=100s): {l2_fp32:.4f} | Time: {time_fp32:.2f}s")
    print(f"  AMP  | Final PDE: {amp_pde_final:.4e} | Total Loss: {amp_loss_final:.4e} | "
          f"L2 err (t=100s): {l2_amp:.4f} | Time: {time_amp:.2f}s")

    print("\n" + "-" * 60)
    amp_failed = (np.isnan(amp_loss_final) or np.isinf(amp_loss_final))
    amp_degraded = (not amp_failed and amp_loss_final > 10 * fp32_loss_final)

    if amp_failed:
        print("  VERDICT: DROP AMP.")
        print("  Reason: AMP produced NaN/Inf losses with create_graph=True.")
        print("  Proceeding with FP32 only for 3D training.")
    elif amp_degraded:
        print("  VERDICT: DROP AMP.")
        print(f"  Reason: AMP final loss ({amp_loss_final:.4e}) is >10x worse than "
              f"FP32 ({fp32_loss_final:.4e}).")
        print("  Proceeding with FP32 only for 3D training.")
    else:
        print("  VERDICT: AMP IS STABLE.")
        print("  Both runs converged comparably. Proceed with mixed precision in 3D.")
    print("-" * 60)

    # Confirmation: no dataset loading
    print("\nCONFIRMATION: No external dataset was downloaded or loaded.")
    print("All training data = LHS-sampled coordinates. All validation = inline analytical solution.")
