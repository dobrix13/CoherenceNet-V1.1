"""
Experiment 4: H27 Verification Protocol

This experiment tests whether max observed fragmentation (D_t max proxy) follows:
    H27: dist_max ~= psi_base / 27

Protocol:
1) Multi-seed stability test with psi=42 and canonical harmonics.
2) Psi sensitivity (does dist_max scale with psi/27?).
3) Harmonic ablation (canonical harmonics vs alternative set).

The script prints summary statistics and saves a figure in results/.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add parent directory to path for imports
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from core import CoherenceDynamicsModule, HarmonicOptimizer


class SimpleNet(nn.Module):
    """Basic 3-layer feedforward network for synthetic task."""

    def __init__(self, input_dim: int = 20, hidden_dim: int = 64, output_dim: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        x = F.relu(self.fc1(x))
        act = F.relu(self.fc2(x))
        logits = self.fc3(act)
        if return_activations:
            return logits, act
        return logits


def make_noisy_dataset(seed: int, n_samples: int = 500, noise_ratio: float = 0.10) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create synthetic binary classification data with controlled label noise."""
    torch.manual_seed(seed)
    x = torch.randn(n_samples, 20)
    y = (x[:, 0] + x[:, 1] > 0).long()

    n_noise = int(noise_ratio * n_samples)
    noise_idx = torch.randperm(n_samples)[:n_noise]
    y[noise_idx] = 1 - y[noise_idx]
    return x, y


def normal_ci_95(values: Sequence[float]) -> Tuple[float, float]:
    """95% normal-approx CI for sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    n = max(1, arr.size)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    margin = 1.96 * (std / np.sqrt(n)) if n > 1 else 0.0
    return mean - margin, mean + margin


def run_experiment(seed: int, psi_base: float, harmonics: List[int], epochs: int = 100) -> Dict[str, float]:
    """Run one training trajectory and return tracked H27-relevant metrics."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_train, y_train = make_noisy_dataset(seed=seed, n_samples=500, noise_ratio=0.10)

    model = SimpleNet()
    init_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(init_state)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    cdm = CoherenceDynamicsModule(
        psi_base=psi_base,
        lambda_coherence=0.01,
        harmonics=harmonics,
        exclude_self_similarity=True,
    )
    harmonic_opt = HarmonicOptimizer(optimizer, base_lr=0.005)
    criterion = nn.CrossEntropyLoss()

    d_max = 0.0
    theta_hist: List[float] = []

    for epoch in range(epochs):
        optimizer.zero_grad()
        logits, activations = model(x_train, return_activations=True)
        loss_task = criterion(logits, y_train)

        # First backward to expose gradients for R_t in CDM.
        loss_task.backward(retain_graph=True)

        theta_full, _, _, d_t, base_theta_tensor = cdm(activations, model, epoch)
        d_max = max(d_max, float(d_t))

        loss_total = loss_task - (cdm.lambda_coherence * base_theta_tensor)

        optimizer.zero_grad()
        loss_total.backward()
        harmonic_opt.step_with_coherence(theta_full, cdm.psi_base)

        theta_hist.append(float(theta_full))

    return {
        "d_max": d_max,
        "theta_last": theta_hist[-1] if theta_hist else psi_base,
        "theta_mean": float(np.mean(theta_hist)) if theta_hist else psi_base,
    }


def main() -> None:
    print("=" * 70)
    print("EXPERIMENT 4: H27 VERIFICATION PROTOCOL")
    print("=" * 70)

    expected_42 = 42.0 / 27.0

    # 1) Multi-seed stability with canonical setting.
    num_seeds = 50
    canonical_harmonics = [1, 3, 6, 9, 11]

    print(f"\n[1/3] Multi-seed stability test ({num_seeds} seeds)")
    print("      psi_base=42.0, harmonics=[1,3,6,9,11]")

    seed_metrics = [run_experiment(seed=s, psi_base=42.0, harmonics=canonical_harmonics) for s in range(num_seeds)]
    d_vals = [m["d_max"] for m in seed_metrics]

    mean_d = float(np.mean(d_vals))
    std_d = float(np.std(d_vals, ddof=1))
    ci_low, ci_high = normal_ci_95(d_vals)

    print(f"      expected psi/27: {expected_42:.6f}")
    print(f"      observed mean d_max: {mean_d:.6f}")
    print(f"      observed std d_max: {std_d:.6f}")
    print(f"      95% CI of mean: [{ci_low:.6f}, {ci_high:.6f}]")

    # 2) Psi sensitivity.
    print("\n[2/3] Psi sensitivity test")
    psi_values = [30.0, 36.0, 42.0, 48.0, 54.0]
    psi_summary: List[Tuple[float, float, float]] = []

    for psi in psi_values:
        vals = [run_experiment(seed=s, psi_base=psi, harmonics=canonical_harmonics)["d_max"] for s in range(10)]
        obs = float(np.mean(vals))
        target = psi / 27.0
        psi_summary.append((psi, target, obs))
        print(f"      psi={psi:>4.1f} | target psi/27={target:.6f} | observed mean d_max={obs:.6f}")

    # 3) Harmonic ablation.
    print("\n[3/3] Harmonic ablation test")
    alt_harmonics = [2, 5, 8, 13, 17]
    canonical_vals = [run_experiment(seed=s, psi_base=42.0, harmonics=canonical_harmonics)["d_max"] for s in range(20)]
    ablated_vals = [run_experiment(seed=s, psi_base=42.0, harmonics=alt_harmonics)["d_max"] for s in range(20)]

    can_mean = float(np.mean(canonical_vals))
    abl_mean = float(np.mean(ablated_vals))
    print(f"      canonical {canonical_harmonics} mean d_max: {can_mean:.6f}")
    print(f"      ablated   {alt_harmonics} mean d_max: {abl_mean:.6f}")
    print(f"      delta (canonical - ablated): {can_mean - abl_mean:+.6f}")

    # Save summary plot.
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: distribution under canonical multi-seed.
    ax = axes[0]
    ax.hist(d_vals, bins=12, color="#1f77b4", alpha=0.8, edgecolor="white")
    ax.axvline(expected_42, color="red", linestyle="--", linewidth=2, label="target psi/27")
    ax.set_title("H27 Multi-Seed d_max Distribution")
    ax.set_xlabel("d_max")
    ax.set_ylabel("count")
    ax.legend()
    ax.grid(alpha=0.25)

    # Right: psi scaling target vs observed.
    ax = axes[1]
    psi_arr = np.array([x[0] for x in psi_summary], dtype=np.float64)
    target_arr = np.array([x[1] for x in psi_summary], dtype=np.float64)
    observed_arr = np.array([x[2] for x in psi_summary], dtype=np.float64)
    ax.plot(psi_arr, target_arr, marker="o", linewidth=2, label="target psi/27")
    ax.plot(psi_arr, observed_arr, marker="s", linewidth=2, label="observed mean d_max")
    ax.set_title("Psi Sensitivity")
    ax.set_xlabel("psi_base")
    ax.set_ylabel("d_max")
    ax.legend()
    ax.grid(alpha=0.25)

    plt.tight_layout()
    output_file = output_dir / "exp_h27_verification.png"
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved figure: {output_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()
