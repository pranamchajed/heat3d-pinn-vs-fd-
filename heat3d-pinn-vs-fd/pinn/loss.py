import torch

def compute_pde_loss(model, interior_pts, alpha):
    """Compute the residual of the heat equation at interior points."""
    if not interior_pts.requires_grad:
        interior_pts.requires_grad_(True)
        
    T_hat = model(interior_pts)
    
    # First derivatives: dT/dx, dT/dy, dT/dz, dT/dt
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
    
    # Second derivatives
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
    
    residual = dT_dt - alpha * (d2T_dx2 + d2T_dy2 + d2T_dz2)
    return torch.mean(residual**2)

def compute_ic_loss(model, ic_pts, T_init, L: float = 1.0):
    """Compute the Mean Squared Error for the Initial Condition.
    
    Supports:
    - 'sin_mode': Problem A harmonic eigenmode sin(pi*x/L)*sin(pi*y/L)*sin(pi*z/L)
    - float / int: uniform initial temperature
    - callable / torch.Tensor: custom spatial profile
    """
    T_hat = model(ic_pts)
    if isinstance(T_init, str) and T_init == 'sin_mode':
        x = ic_pts[:, 0:1]
        y = ic_pts[:, 1:2]
        z = ic_pts[:, 2:3]
        T_target = torch.sin(torch.pi * x / L) * torch.sin(torch.pi * y / L) * torch.sin(torch.pi * z / L)
    elif isinstance(T_init, str) and T_init == 'multi_mode':
        x = ic_pts[:, 0:1]
        y = ic_pts[:, 1:2]
        z = ic_pts[:, 2:3]
        T111 = torch.sin(torch.pi * x / L) * torch.sin(torch.pi * y / L) * torch.sin(torch.pi * z / L)
        T211 = torch.sin(2.0 * torch.pi * x / L) * torch.sin(torch.pi * y / L) * torch.sin(torch.pi * z / L)
        T121 = torch.sin(torch.pi * x / L) * torch.sin(2.0 * torch.pi * y / L) * torch.sin(torch.pi * z / L)
        T112 = torch.sin(torch.pi * x / L) * torch.sin(torch.pi * y / L) * torch.sin(2.0 * torch.pi * z / L)
        T_target = T111 + 0.5 * (T211 + T121 + T112)
    elif callable(T_init):
        T_target = T_init(ic_pts[:, 0:1], ic_pts[:, 1:2], ic_pts[:, 2:3])
    elif isinstance(T_init, torch.Tensor):
        T_target = T_init
    else:
        T_target = float(T_init)
        
    return torch.mean((T_hat - T_target)**2)


def compute_bc_loss(model, boundary_data, bc_config):
    """Compute the Mean Squared Error for Boundary Conditions on all faces."""
    loss_bc = 0.0
    for face_name, pts in boundary_data:
        T_hat = model(pts)
        T_target = float(bc_config[face_name])
        loss_bc += torch.mean((T_hat - T_target)**2)
    return loss_bc / len(boundary_data)

