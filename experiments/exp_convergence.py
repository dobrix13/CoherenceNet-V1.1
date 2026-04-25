"""
Experiment 1: Convergence Speed
================================

This experiment compares convergence speed between:
- Standard Adam optimizer
- CoherenceNet (CDM + Harmonic Optimizer)

Both models start from identical initialization to ensure fair comparison.
Clean synthetic data (no noise) to isolate learning dynamics.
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

from core import CoherenceDynamicsModule, HarmonicOptimizer


# ============================================================
# 1. SIMPLE BASELINE NETWORK
# ============================================================
class SimpleNet(nn.Module):
    """Basic 3-layer feedforward network for synthetic task."""
    
    def __init__(self, input_dim: int = 20, hidden_dim: int = 64, output_dim: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x, return_activations=False):
        """Forward pass with optional activation output."""
        x = F.relu(self.fc1(x))
        act = F.relu(self.fc2(x))
        logits = self.fc3(act)
        
        if return_activations:
            return logits, act
        return logits


# ============================================================
# 2. SYNTHETIC DATASET
# ============================================================
print("=" * 60)
print("EXPERIMENT 1: CONVERGENCE SPEED COMPARISON")
print("=" * 60)

torch.manual_seed(42)

# Clean training data (no noise for convergence test)
N_train = 1000
X_train = torch.randn(N_train, 20)
# Learnable logic: class 1 if (feature_0 + feature_1 > 0)
y_train = (X_train[:, 0] + X_train[:, 1] > 0).long()

print(f"\n📊 Dataset: {N_train} clean training samples")
print(f"   Task: Binary classification (X[:, 0] + X[:, 1] > 0)")


# ============================================================
# 3. INITIALIZE MODELS WITH SHARED WEIGHTS
# ============================================================
# Create base model and save initial weights
base_model = SimpleNet()
initial_weights = copy.deepcopy(base_model.state_dict())

print(f"\n🔧 Creating two models from identical initial weights...")


# ============================================================
# 4. TRAINING CONFIGURATION
# ============================================================
epochs = 150
criterion = nn.CrossEntropyLoss()

# ============================================================
# Model A: Standard Adam
# ============================================================
print(f"\n🚀 Training Model A: Standard Adam")
print(f"   Base LR: 0.005")

model_A = SimpleNet()
model_A.load_state_dict(copy.deepcopy(initial_weights))
opt_A = torch.optim.Adam(model_A.parameters(), lr=0.005)

loss_history_A = []

for epoch in range(epochs):
    opt_A.zero_grad()
    outputs = model_A(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    opt_A.step()
    
    loss_history_A.append(loss.item())
    
    if (epoch + 1) % 30 == 0:
        print(f"   Epoch {epoch+1:3d}/150 | Loss: {loss.item():.6f}")


# ============================================================
# Model B: CoherenceNet with CDM + Harmonic Optimizer
# ============================================================
print(f"\n🌌 Training Model B: CoherenceNet")
print(f"   Base LR: 0.005 (modulated by coherence)")
print(f"   Psi-base: 42.0 (high-inertia baseline)")
print(f"   Lambda-coherence: 0.01 (coherence loss weight)")

model_B = SimpleNet()
model_B.load_state_dict(copy.deepcopy(initial_weights))
opt_B = torch.optim.Adam(model_B.parameters(), lr=0.005)

# Initialize coherence modules
cdm = CoherenceDynamicsModule(
    psi_base=42.0,
    lambda_coherence=0.01,
    exclude_self_similarity=True,
)
harmonic_opt = HarmonicOptimizer(opt_B, base_lr=0.005)

loss_history_B = []
theta_history = []
c_history = []
r_history = []
d_history = []

for epoch in range(epochs):
    opt_B.zero_grad()
    outputs, activations = model_B(X_train, return_activations=True)
    loss_task = criterion(outputs, y_train)
    
    # Backward pass for task loss
    loss_task.backward(retain_graph=True)
    
    # Compute coherence metrics
    theta_full, c_t, r_t, d_t, base_theta_tensor = cdm(activations, model_B, epoch)
    
    # Coherence-aware total loss: task loss - lambda * coherence_bonus
    loss_total = loss_task - (cdm.lambda_coherence * base_theta_tensor)
    
    # Clear gradients and update with coherence loss
    opt_B.zero_grad()
    loss_total.backward()
    
    # Step with theta-modulated learning rate
    harmonic_opt.step_with_coherence(theta_full, cdm.psi_base)
    
    loss_history_B.append(loss_task.item())
    theta_history.append(theta_full)
    c_history.append(c_t)
    r_history.append(r_t)
    d_history.append(d_t)
    
    if (epoch + 1) % 30 == 0:
        print(f"   Epoch {epoch+1:3d}/150 | Task Loss: {loss_task.item():.6f} | "
              f"Θ: {theta_full:.3f} (C:{c_t:.3f}, R:{r_t:.3f}, D:{d_t:.3f})")


# ============================================================
# 5. RESULTS ANALYSIS
# ============================================================
print(f"\n{'=' * 60}")
print(f"RESULTS")
print(f"{'=' * 60}")

final_loss_A = loss_history_A[-1]
final_loss_B = loss_history_B[-1]
improvement = (final_loss_A - final_loss_B) / final_loss_A * 100 if final_loss_A > 0 else 0

print(f"\n📈 Final Loss:")
print(f"   Model A (Standard Adam): {final_loss_A:.6f}")
print(f"   Model B (CoherenceNet):  {final_loss_B:.6f}")
print(f"   Improvement: {improvement:.2f}%")

# Find convergence epoch (loss < 0.1)
convergence_A = next((i for i, loss in enumerate(loss_history_A) if loss < 0.1), None)
convergence_B = next((i for i, loss in enumerate(loss_history_B) if loss < 0.1), None)

if convergence_A is not None:
    print(f"\n⚡ Convergence (loss < 0.1):")
    print(f"   Model A: Epoch {convergence_A + 1}")
else:
    print(f"\n⚡ Model A: Did not reach loss < 0.1")

if convergence_B is not None:
    print(f"   Model B: Epoch {convergence_B + 1}")
    speedup = convergence_A / convergence_B if convergence_A else float('inf')
    if speedup != float('inf'):
        print(f"   Speedup: {speedup:.2f}x faster")
else:
    print(f"   Model B: Did not reach loss < 0.1")


# ============================================================
# 6. VISUALIZATION
# ============================================================
output_dir = Path(__file__).parent.parent / "results"
output_dir.mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Convergence Comparison
ax = axes[0]
ax.plot(loss_history_A, label="Model A: Standard Adam", color='blue', alpha=0.7, linewidth=2)
ax.plot(loss_history_B, label="Model B: CoherenceNet", color='red', linewidth=2.5)
ax.axhline(y=0.1, color='gray', linestyle='--', alpha=0.5, label='Convergence threshold')
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Task Loss", fontsize=11)
ax.set_title("Convergence Speed Comparison", fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Plot 2: Coherence Field Evolution
ax = axes[1]
ax.plot(theta_history, label="Θ(t): Coherence Field", color='purple', linewidth=2)
ax.fill_between(range(len(theta_history)), theta_history, alpha=0.2, color='purple')
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Θ Value", fontsize=11)
ax.set_title("Harmonic Coherence Field: Θ(t)", fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
output_file = output_dir / "exp_convergence.png"
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"\n✅ Results saved to: {output_file}")

plt.close()

# Also save internal metrics
fig, axes = plt.subplots(3, 1, figsize=(10, 9))

ax = axes[0]
ax.plot(c_history, color='green', alpha=0.7)
ax.set_ylabel("C(t): Coherence", fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_title("Internal Coherence Metrics", fontsize=12, fontweight='bold')

ax = axes[1]
ax.plot(r_history, color='orange', alpha=0.7)
ax.set_ylabel("R(t): Gradient Stability", fontsize=10)
ax.grid(True, alpha=0.3)

ax = axes[2]
ax.plot(d_history, color='brown', alpha=0.7)
ax.set_ylabel("D(t): Activation Entropy", fontsize=10)
ax.set_xlabel("Epoch", fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
metrics_file = output_dir / "exp_convergence_metrics.png"
plt.savefig(metrics_file, dpi=150, bbox_inches='tight')
print(f"✅ Metrics saved to: {metrics_file}")

print(f"\n{'=' * 60}\n")
