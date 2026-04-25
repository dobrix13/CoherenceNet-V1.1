"""
Experiment 3: Ablation Study
=============================

Compare full CoherenceNet against simplified variants:
- Full CoherenceNet: phi = 1.618... (golden ratio), harmonics = [1, 3, 6, 9, 11]
- Ablated: phi = 1.0 (rational), harmonics = [1] (single frequency)

This demonstrates the value of quasi-periodic multi-scale exploration.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import copy
from pathlib import Path

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from core import HarmonicOptimizer


# ============================================================
# 1. ABLATED COHERENCE DYNAMICS MODULE
# ============================================================
class CoherenceDynamicsModuleAblated(nn.Module):
    """
    Simplified CDM for ablation study.
    Modifications: phi = 1.0 (rational), harmonics = [1] (single frequency)
    """
    
    def __init__(self, psi_base=42.0, lambda_coherence=0.01):
        super().__init__()
        self.psi_base = psi_base
        self.lambda_coherence = lambda_coherence
        self.phi = 1.0  # Rational instead of golden ratio
        self.harmonics = [1]  # Single frequency instead of multi-scale
        self.epsilon = 1e-8
        self.ema_grad_norm = None
        self.ema_theta = None
    
    def compute_C_t(self, activations):
        h_norm = F.normalize(activations, p=2, dim=1)
        sim = torch.matmul(h_norm, h_norm.t())
        n = activations.size(0)
        if n <= 1:
            return torch.tensor(1.0, device=activations.device, dtype=activations.dtype)
        off_diag = torch.sum(sim) - sim.diag().sum()
        return off_diag / (n * (n - 1))
    
    def compute_R_t(self, model):
        total_norm = sum(p.grad.data.norm(2).item() ** 2 for p in model.parameters() 
                        if p.grad is not None) ** 0.5
        if self.ema_grad_norm is None:
            self.ema_grad_norm = total_norm
            return torch.tensor(1.0, device=next(model.parameters()).device)
        self.ema_grad_norm = 0.9 * self.ema_grad_norm + 0.1 * total_norm
        R_t = 1.0 / (abs(total_norm - self.ema_grad_norm) + self.epsilon)
        return torch.clamp(torch.tensor(R_t, device=next(model.parameters()).device), 
                          min=0.1, max=10.0)
    
    def compute_D_t(self, activations):
        log_p = F.log_softmax(activations, dim=-1)
        p = torch.exp(log_p)
        p_global = torch.mean(p, dim=0, keepdim=True)
        kl_div = F.kl_div(log_p, p_global.expand_as(p), 
                         reduction='batchmean')
        return torch.clamp(kl_div, min=1e-6, max=10.0)
    
    def forward(self, activations, model, step_t):
        C_t = self.compute_C_t(activations)
        R_t = self.compute_R_t(model)
        D_t = self.compute_D_t(activations)
        
        base_theta_tensor = torch.log(((C_t * R_t) / (D_t + 1e-6)) + 1.0)
        base_theta_val = base_theta_tensor.item()
        
        # Ablated: only single sine frequency
        import math
        harmonic_sum = sum(math.sin(step_t * n * self.phi * math.pi) 
                          for n in self.harmonics)
        harmonic_multiplier = base_theta_val * (harmonic_sum / len(self.harmonics))
        
        theta_full = harmonic_multiplier + self.psi_base
        
        if self.ema_theta is None:
            self.ema_theta = theta_full
        else:
            self.ema_theta = 0.9 * self.ema_theta + 0.1 * theta_full
        
        return self.ema_theta, C_t.item(), R_t.item(), D_t.item(), base_theta_tensor
    
    def reset_state(self):
        self.ema_grad_norm = None
        self.ema_theta = None


# ============================================================
# 2. FULL COHERENCE DYNAMICS MODULE (for comparison)
# ============================================================
class CoherenceDynamicsModuleFull(nn.Module):
    """Full CDM with golden ratio and multi-scale harmonics."""
    
    def __init__(self, psi_base=42.0, lambda_coherence=0.01):
        super().__init__()
        self.psi_base = psi_base
        self.lambda_coherence = lambda_coherence
        self.phi = 1.61803398875  # Golden ratio
        self.harmonics = [1, 3, 6, 9, 11]  # Multi-scale
        self.epsilon = 1e-8
        self.ema_grad_norm = None
        self.ema_theta = None
    
    def compute_C_t(self, activations):
        h_norm = F.normalize(activations, p=2, dim=1)
        sim = torch.matmul(h_norm, h_norm.t())
        n = activations.size(0)
        if n <= 1:
            return torch.tensor(1.0, device=activations.device, dtype=activations.dtype)
        off_diag = torch.sum(sim) - sim.diag().sum()
        return off_diag / (n * (n - 1))
    
    def compute_R_t(self, model):
        total_norm = sum(p.grad.data.norm(2).item() ** 2 for p in model.parameters() 
                        if p.grad is not None) ** 0.5
        if self.ema_grad_norm is None:
            self.ema_grad_norm = total_norm
            return torch.tensor(1.0, device=next(model.parameters()).device)
        self.ema_grad_norm = 0.9 * self.ema_grad_norm + 0.1 * total_norm
        R_t = 1.0 / (abs(total_norm - self.ema_grad_norm) + self.epsilon)
        return torch.clamp(torch.tensor(R_t, device=next(model.parameters()).device), 
                          min=0.1, max=10.0)
    
    def compute_D_t(self, activations):
        log_p = F.log_softmax(activations, dim=-1)
        p = torch.exp(log_p)
        p_global = torch.mean(p, dim=0, keepdim=True)
        kl_div = F.kl_div(log_p, p_global.expand_as(p), 
                         reduction='batchmean')
        return torch.clamp(kl_div, min=1e-6, max=10.0)
    
    def forward(self, activations, model, step_t):
        C_t = self.compute_C_t(activations)
        R_t = self.compute_R_t(model)
        D_t = self.compute_D_t(activations)
        
        base_theta_tensor = torch.log(((C_t * R_t) / (D_t + 1e-6)) + 1.0)
        base_theta_val = base_theta_tensor.item()
        
        # Full: multi-scale exploration
        import math
        harmonic_sum = sum(math.sin(step_t * n * self.phi * math.pi) 
                          for n in self.harmonics)
        harmonic_multiplier = base_theta_val * (harmonic_sum / len(self.harmonics))
        
        theta_full = harmonic_multiplier + self.psi_base
        
        if self.ema_theta is None:
            self.ema_theta = theta_full
        else:
            self.ema_theta = 0.9 * self.ema_theta + 0.1 * theta_full
        
        return self.ema_theta, C_t.item(), R_t.item(), D_t.item(), base_theta_tensor
    
    def reset_state(self):
        self.ema_grad_norm = None
        self.ema_theta = None


# ============================================================
# 3. SIMPLE BASELINE NETWORK
# ============================================================
class SimpleNet(nn.Module):
    """Basic 3-layer feedforward network for synthetic task."""
    
    def __init__(self, input_dim=20, hidden_dim=64, output_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x, return_activations=False):
        x = F.relu(self.fc1(x))
        act = F.relu(self.fc2(x))
        logits = self.fc3(act)
        
        if return_activations:
            return logits, act
        return logits


# ============================================================
# 4. DATASET
# ============================================================
print("=" * 60)
print("EXPERIMENT 3: ABLATION STUDY")
print("=" * 60)

torch.manual_seed(42)

N_train = 1000
X_train = torch.randn(N_train, 20)
y_train = (X_train[:, 0] + X_train[:, 1] > 0).long()

print(f"\n📊 Dataset: {N_train} clean samples")
print(f"\n🔍 Ablation Comparison:")
print(f"   Full:    phi=1.618 (golden),  harmonics=[1,3,6,9,11]  (multi-scale)")
print(f"   Ablated: phi=1.0   (rational), harmonics=[1]           (single freq)")


# ============================================================
# 5. TRAINING CONFIGURATION
# ============================================================
epochs = 150
criterion = nn.CrossEntropyLoss()

# ============================================================
# Full CoherenceNet
# ============================================================
print(f"\n🌌 Training FULL CoherenceNet (multi-scale)...")

base_model = SimpleNet()
initial_weights = copy.deepcopy(base_model.state_dict())

model_full = SimpleNet()
model_full.load_state_dict(copy.deepcopy(initial_weights))
opt_full = torch.optim.Adam(model_full.parameters(), lr=0.005)
cdm_full = CoherenceDynamicsModuleFull(psi_base=42.0, lambda_coherence=0.01)
harmonic_opt_full = HarmonicOptimizer(opt_full, base_lr=0.005)

loss_history_full = []
theta_history_full = []

for epoch in range(epochs):
    opt_full.zero_grad()
    outputs, activations = model_full(X_train, return_activations=True)
    loss_task = criterion(outputs, y_train)
    loss_task.backward(retain_graph=True)
    
    theta_full, c_t, r_t, d_t, base_theta_tensor = cdm_full(activations, model_full, epoch)
    loss_total = loss_task - (cdm_full.lambda_coherence * base_theta_tensor)
    
    opt_full.zero_grad()
    loss_total.backward()
    harmonic_opt_full.step_with_coherence(theta_full, cdm_full.psi_base)
    
    loss_history_full.append(loss_task.item())
    theta_history_full.append(theta_full)
    
    if (epoch + 1) % 30 == 0:
        print(f"   Epoch {epoch+1:3d}/150 | Loss: {loss_task.item():.6f} | Θ: {theta_full:.3f}")


# ============================================================
# Ablated CoherenceNet
# ============================================================
print(f"\n📌 Training ABLATED CoherenceNet (single-scale)...")

model_ablated = SimpleNet()
model_ablated.load_state_dict(copy.deepcopy(initial_weights))
opt_ablated = torch.optim.Adam(model_ablated.parameters(), lr=0.005)
cdm_ablated = CoherenceDynamicsModuleAblated(psi_base=42.0, lambda_coherence=0.01)
harmonic_opt_ablated = HarmonicOptimizer(opt_ablated, base_lr=0.005)

loss_history_ablated = []
theta_history_ablated = []

for epoch in range(epochs):
    opt_ablated.zero_grad()
    outputs, activations = model_ablated(X_train, return_activations=True)
    loss_task = criterion(outputs, y_train)
    loss_task.backward(retain_graph=True)
    
    theta_full, c_t, r_t, d_t, base_theta_tensor = cdm_ablated(activations, model_ablated, epoch)
    loss_total = loss_task - (cdm_ablated.lambda_coherence * base_theta_tensor)
    
    opt_ablated.zero_grad()
    loss_total.backward()
    harmonic_opt_ablated.step_with_coherence(theta_full, cdm_ablated.psi_base)
    
    loss_history_ablated.append(loss_task.item())
    theta_history_ablated.append(theta_full)
    
    if (epoch + 1) % 30 == 0:
        print(f"   Epoch {epoch+1:3d}/150 | Loss: {loss_task.item():.6f} | Θ: {theta_full:.3f}")


# ============================================================
# 6. RESULTS ANALYSIS
# ============================================================
print(f"\n{'=' * 60}")
print(f"RESULTS")
print(f"{'=' * 60}")

final_loss_full = loss_history_full[-1]
final_loss_ablated = loss_history_ablated[-1]
improvement = (final_loss_ablated - final_loss_full) / final_loss_ablated * 100

print(f"\n📈 Final Loss:")
print(f"   Full:    {final_loss_full:.6f}")
print(f"   Ablated: {final_loss_ablated:.6f}")
print(f"   Gain: {improvement:.2f}%")

# Find convergence epoch (loss < 0.1)
convergence_full = next((i for i, loss in enumerate(loss_history_full) if loss < 0.1), None)
convergence_ablated = next((i for i, loss in enumerate(loss_history_ablated) if loss < 0.1), None)

print(f"\n⚡ Convergence (loss < 0.1):")
if convergence_full:
    print(f"   Full:    Epoch {convergence_full + 1}")
else:
    print(f"   Full:    Did not converge")
    
if convergence_ablated:
    print(f"   Ablated: Epoch {convergence_ablated + 1}")
else:
    print(f"   Ablated: Did not converge")


# ============================================================
# 7. VISUALIZATION
# ============================================================
output_dir = Path(__file__).parent.parent / "results"
output_dir.mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Loss Convergence Comparison
ax = axes[0]
ax.plot(loss_history_full, label="Full: φ=1.618, harmonics=[1,3,6,9,11]", 
        color='green', linewidth=2.5)
ax.plot(loss_history_ablated, label="Ablated: φ=1.0, harmonics=[1]", 
        color='orange', linewidth=2.5, alpha=0.8)
ax.axhline(y=0.1, color='gray', linestyle='--', alpha=0.5, label='Convergence threshold')
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Task Loss", fontsize=11)
ax.set_title("Ablation: Multi-Scale vs Single-Scale Exploration", 
            fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Plot 2: Theta Evolution Comparison
ax = axes[1]
ax.plot(theta_history_full, label="Full CoherenceNet", 
        color='green', alpha=0.7, linewidth=2)
ax.plot(theta_history_ablated, label="Ablated CoherenceNet", 
        color='orange', alpha=0.7, linewidth=2)
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Θ Value", fontsize=11)
ax.set_title("Coherence Field Evolution Comparison", fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
output_file = output_dir / "exp_ablation.png"
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"\n✅ Results saved to: {output_file}")

plt.close()

print(f"\n{'=' * 60}\n")
