"""
Experiment 2: Noise Robustness
===============================

This experiment tests generalization under label noise.
- Training data: 1000 samples with 20% corrupted labels
- Test data: 500 clean samples for unbiased evaluation

CoherenceNet's D(t) entropy filter should detect and resist noise,
while standard Adam will overfit to the corrupted labels.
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
# 2. EVALUATION HELPER
# ============================================================
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """
    Evaluate model accuracy on clean validation set.
    
    Args:
        model: Neural network
        X: Input features
        y: Target labels
        
    Returns:
        Accuracy (0-1)
    """
    model.eval()
    with torch.no_grad():
        preds = torch.argmax(model(X), dim=1)
        acc = (preds == y).float().mean().item()
    model.train()
    return acc


# ============================================================
# 3. DATASET WITH NOISE
# ============================================================
print("=" * 60)
print("EXPERIMENT 2: NOISE ROBUSTNESS (Label Corruption)")
print("=" * 60)

torch.manual_seed(42)

# Training data with corrupted labels
N_train = 1000
N_test = 500

X_train = torch.randn(N_train, 20)
y_train = (X_train[:, 0] + X_train[:, 1] > 0).long()

# Corrupt 20% of training labels
noise_ratio = 0.20
noise_idx = torch.randperm(N_train)[:int(noise_ratio * N_train)]
y_train[noise_idx] = 1 - y_train[noise_idx]

print(f"\n📊 Training Dataset:")
print(f"   Samples: {N_train}")
print(f"   Label Noise: {noise_ratio*100:.0f}% ({len(noise_idx)} labels flipped)")
print(f"   Task: Binary classification (X[:, 0] + X[:, 1] > 0)")

# Clean test data
X_test = torch.randn(N_test, 20)
y_test = (X_test[:, 0] + X_test[:, 1] > 0).long()

print(f"\n📊 Test Dataset:")
print(f"   Samples: {N_test}")
print(f"   Clean labels (no corruption)")


# ============================================================
# 4. INITIALIZE MODELS WITH SHARED WEIGHTS
# ============================================================
base_model = SimpleNet()
initial_weights = copy.deepcopy(base_model.state_dict())

print(f"\n🔧 Creating two models from identical initial weights...")


# ============================================================
# 5. TRAINING CONFIGURATION
# ============================================================
epochs = 150
criterion = nn.CrossEntropyLoss()

# ============================================================
# Model A: Standard Adam (Will overfit to noise)
# ============================================================
print(f"\n🚀 Training Model A: Standard Adam")
print(f"   Base LR: 0.005")

model_A = SimpleNet()
model_A.load_state_dict(copy.deepcopy(initial_weights))
opt_A = torch.optim.Adam(model_A.parameters(), lr=0.005)

acc_history_A = []

for epoch in range(epochs):
    opt_A.zero_grad()
    outputs = model_A(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    opt_A.step()
    
    # Evaluate on clean test set
    acc = evaluate(model_A, X_test, y_test)
    acc_history_A.append(acc)
    
    if (epoch + 1) % 30 == 0:
        print(f"   Epoch {epoch+1:3d}/150 | Test Accuracy: {acc:.4f}")


# ============================================================
# Model B: CoherenceNet (Should resist noise)
# ============================================================
print(f"\n🌌 Training Model B: CoherenceNet")
print(f"   Base LR: 0.005 (modulated by coherence)")
print(f"   Psi-base: 42.0")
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

acc_history_B = []
theta_history = []

for epoch in range(epochs):
    opt_B.zero_grad()
    outputs, activations = model_B(X_train, return_activations=True)
    loss_task = criterion(outputs, y_train)
    
    # Backward pass for task loss
    loss_task.backward(retain_graph=True)
    
    # Compute coherence metrics - D(t) entropy should detect noise!
    theta_full, c_t, r_t, d_t, base_theta_tensor = cdm(activations, model_B, epoch)
    
    # Coherence-aware total loss
    loss_total = loss_task - (cdm.lambda_coherence * base_theta_tensor)
    
    # Clear gradients and update with coherence loss
    opt_B.zero_grad()
    loss_total.backward()
    
    # Step with theta-modulated learning rate
    harmonic_opt.step_with_coherence(theta_full, cdm.psi_base)
    
    # Evaluate on clean test set
    acc = evaluate(model_B, X_test, y_test)
    acc_history_B.append(acc)
    theta_history.append(theta_full)
    
    if (epoch + 1) % 30 == 0:
        print(f"   Epoch {epoch+1:3d}/150 | Test Accuracy: {acc:.4f} | Θ: {theta_full:.3f}")


# ============================================================
# 6. RESULTS ANALYSIS
# ============================================================
print(f"\n{'=' * 60}")
print(f"RESULTS")
print(f"{'=' * 60}")

final_acc_A = acc_history_A[-1]
final_acc_B = acc_history_B[-1]

print(f"\n📈 Final Test Accuracy:")
print(f"   Model A (Standard Adam): {final_acc_A:.4f}")
print(f"   Model B (CoherenceNet):  {final_acc_B:.4f}")
print(f"   Advantage: {(final_acc_B - final_acc_A)*100:.2f} percentage points")

# Find peak accuracy
peak_acc_A = max(acc_history_A)
peak_idx_A = acc_history_A.index(peak_acc_A)
peak_acc_B = max(acc_history_B)
peak_idx_B = acc_history_B.index(peak_acc_B)

print(f"\n🎯 Peak Test Accuracy:")
print(f"   Model A: {peak_acc_A:.4f} at epoch {peak_idx_A + 1}")
print(f"   Model B: {peak_acc_B:.4f} at epoch {peak_idx_B + 1}")

# Measure generalization (resistance to overfitting)
# Overfitting = drop from peak accuracy at the end
overfitting_A = peak_acc_A - final_acc_A
overfitting_B = peak_acc_B - final_acc_B

print(f"\n📉 Overfitting (peak - final):")
print(f"   Model A: {overfitting_A:.4f} (dropped {overfitting_A*100:.2f}%)")
print(f"   Model B: {overfitting_B:.4f} (dropped {overfitting_B*100:.2f}%)")

if overfitting_B < overfitting_A:
    robustness_gain = (overfitting_A - overfitting_B) / overfitting_A * 100
    print(f"\n✅ CoherenceNet shows {robustness_gain:.1f}% BETTER noise resistance!")


# ============================================================
# 7. VISUALIZATION
# ============================================================
output_dir = Path(__file__).parent.parent / "results"
output_dir.mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Test Accuracy Comparison
ax = axes[0]
ax.plot(acc_history_A, label="Model A: Standard Adam (Overfits)", 
        color='blue', alpha=0.7, linewidth=2)
ax.plot(acc_history_B, label="Model B: CoherenceNet (Resists)", 
        color='red', linewidth=2.5)
ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random baseline')
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Test Accuracy", fontsize=11)
ax.set_title("Generalization: Noise Robustness Test\n(20% Corrupted Training Labels)", 
            fontsize=12, fontweight='bold')
ax.legend(fontsize=10, loc='lower right')
ax.grid(True, alpha=0.3)
ax.set_ylim([0.45, 1.0])

# Plot 2: Coherence Field Evolution
ax = axes[1]
ax.plot(theta_history, label="Θ(t): Coherence Field", color='purple', linewidth=2)
ax.fill_between(range(len(theta_history)), theta_history, alpha=0.2, color='purple')
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Θ Value", fontsize=11)
ax.set_title("Coherence Evolution Under Noise", fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
output_file = output_dir / "exp_robustness.png"
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"\n✅ Results saved to: {output_file}")

plt.close()

print(f"\n{'=' * 60}\n")
