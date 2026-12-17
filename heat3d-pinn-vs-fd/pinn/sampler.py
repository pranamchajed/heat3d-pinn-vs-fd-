import torch
import numpy as np
try:
    from pyDOE2 import lhs
except ImportError:
    from scipy.stats import qmc
    def lhs(dim, samples):
        return qmc.LatinHypercube(d=dim).random(n=samples)

class PINNSampler:
    def __init__(self, L: float, t_max: float, device: torch.device):
        self.L = L
        self.t_max = t_max
        self.device = device
        
    def sample_interior(self, n_points: int) -> torch.Tensor:
        """Sample interior points inside the 3D spatial domain and time window."""
        pts = lhs(4, samples=n_points)
        pts[:, 0] *= self.L
        pts[:, 1] *= self.L
        pts[:, 2] *= self.L
        pts[:, 3] *= self.t_max
        
        t_pts = torch.tensor(pts, dtype=torch.float32, device=self.device)
        t_pts.requires_grad_(True)
        return t_pts
        
    def sample_boundary(self, n_points_per_face: int):
        """Sample points on all 6 boundaries over time."""
        faces = [
            ('x_min', 0, 0.0), ('x_max', 0, self.L),
            ('y_min', 1, 0.0), ('y_max', 1, self.L),
            ('z_min', 2, 0.0), ('z_max', 2, self.L),
        ]
        
        boundary_data = []
        for face_name, dim_idx, fix_val in faces:
            pts = lhs(3, samples=n_points_per_face)
            scaled_pts = np.zeros((n_points_per_face, 4))
            
            col_idx = 0
            for i in range(4):
                if i == dim_idx:
                    scaled_pts[:, i] = fix_val
                elif i == 3: # time
                    scaled_pts[:, i] = pts[:, col_idx] * self.t_max
                    col_idx += 1
                else: # other spatial dims
                    scaled_pts[:, i] = pts[:, col_idx] * self.L
                    col_idx += 1
                    
            t_pts = torch.tensor(scaled_pts, dtype=torch.float32, device=self.device)
            t_pts.requires_grad_(True)  # Useful if we ever add Neumann BCs
            boundary_data.append((face_name, t_pts))
            
        return boundary_data
        
    def sample_initial(self, n_points: int) -> torch.Tensor:
        """Sample points at t=0 over the 3D domain."""
        pts = lhs(3, samples=n_points)
        scaled_pts = np.zeros((n_points, 4))
        scaled_pts[:, 0] = pts[:, 0] * self.L
        scaled_pts[:, 1] = pts[:, 1] * self.L
        scaled_pts[:, 2] = pts[:, 2] * self.L
        scaled_pts[:, 3] = 0.0  # t=0
        
        t_pts = torch.tensor(scaled_pts, dtype=torch.float32, device=self.device)
        t_pts.requires_grad_(True)
        return t_pts
