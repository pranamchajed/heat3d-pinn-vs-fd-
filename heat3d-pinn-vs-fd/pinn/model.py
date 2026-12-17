import torch
import torch.nn as nn

class HeatPINN(nn.Module):
    def __init__(self, hidden_layers: int = 6, hidden_units: int = 128):
        super().__init__()
        
        layers = []
        # Input layer: 4 -> hidden_units (x, y, z, t)
        layers.append(nn.Linear(4, hidden_units))
        layers.append(nn.Tanh())
        
        # Hidden layers
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_units, hidden_units))
            layers.append(nn.Tanh())
            
        # Output layer: hidden_units -> 1 (Temperature)
        layers.append(nn.Linear(hidden_units, 1))
        
        self.network = nn.Sequential(*layers)
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
