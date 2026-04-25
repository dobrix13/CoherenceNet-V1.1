"""
Experiment: Neural Coherence Activation

Neironu tīkls, kur slēptā slāņa aktivācijas tiek modulētas ar
2D Seed-of-Life lauka dinamiku (psi_base=27.0).

Palaid:
    python experiments/exp_neural_coherence.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Synthetic task
# ============================================================

def create_synthetic_task(n_samples: int = 4000, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n_samples, 20, generator=g)
    y = (X[:, 0] + X[:, 1] > 0).long()
    return X, y


# ============================================================
# Seed-of-Life field engine (lightweight)
# ============================================================

def seed_of_life_centers(radius: float = 1.0) -> List[Tuple[float, float]]:
    centers = [(0.0, 0.0)]
    for k in range(6):
        a = 2.0 * math.pi * k / 6.0
        centers.append((radius * math.cos(a), radius * math.sin(a)))
    return centers


class FieldCoupler:
    def __init__(
        self,
        grid: int = 32,
        extent: float = 2.4,
        psi_base: float = 27.0,
        q_joy: float = 1.0,
        lambda_21: float = 1.0,
        source_gain: float = 0.6,
        dt: float = 0.02,
        c: float = 1.05,
        gamma: float = 0.12,
        sigma: float = 0.36,
        dist_floor: float = 0.12,
    ):
        self.grid = grid
        self.psi_base = psi_base
        self.q_joy = q_joy
        self.lambda_21 = lambda_21
        self.source_gain = source_gain
        self.dt = dt
        self.c = c
        self.gamma = gamma
        self.phi = 1.61803398875
        self.harmonics = [1, 3, 6, 9, 11]

        x = np.linspace(-extent, extent, grid)
        y = np.linspace(-extent, extent, grid)
        self.X, self.Y = np.meshgrid(x, y)
        self.dx = x[1] - x[0]
        self.dy = y[1] - y[0]

        source = np.zeros_like(self.X)
        for cx, cy in seed_of_life_centers(1.0):
            source += np.exp(-((self.X - cx) ** 2 + (self.Y - cy) ** 2) / (2.0 * sigma * sigma))
        source /= np.max(source) + 1e-12
        self.source = source

        dist = np.sqrt(self.X * self.X + self.Y * self.Y)
        self.dist = np.maximum(dist, dist_floor)

        self.theta_prev = np.zeros_like(self.X)
        self.theta = np.zeros_like(self.X)

    def _lap(self, z: np.ndarray) -> np.ndarray:
        zxx = (np.roll(z, -1, axis=1) - 2.0 * z + np.roll(z, 1, axis=1)) / (self.dx * self.dx)
        zyy = (np.roll(z, -1, axis=0) - 2.0 * z + np.roll(z, 1, axis=0)) / (self.dy * self.dy)
        return zxx + zyy

    def harmonic_drive(self, t: int) -> float:
        h = sum(math.sin(t * n * self.phi * math.pi) for n in self.harmonics) / len(self.harmonics)
        return self.psi_base + self.q_joy * self.lambda_21 * h

    def step(self, t: int) -> float:
        drive = self.harmonic_drive(t)
        dynamic = drive - self.psi_base

        Fsrc = self.source_gain * dynamic * self.source / self.dist
        lap = self._lap(self.theta)

        theta_t = (self.theta - self.theta_prev) / self.dt
        theta_tt = (self.c * self.c) * lap - self.gamma * theta_t + Fsrc

        theta_next = 2.0 * self.theta - self.theta_prev + (self.dt * self.dt) * theta_tt
        theta_next = np.clip(theta_next, -20.0, 20.0)

        self.theta_prev, self.theta = self.theta, theta_next
        return drive

    def hidden_gate(self, hidden_dim: int, beta: float = 1.2) -> torch.Tensor:
        """Sample field into hidden_dim coordinates and map to sigmoid gate."""
        side = int(round(math.sqrt(hidden_dim)))
        if side * side != hidden_dim:
            raise ValueError("hidden_dim must be a perfect square for 2D field sampling")

        idx = np.linspace(0, self.grid - 1, side).astype(np.int64)
        sampled = self.theta[np.ix_(idx, idx)].reshape(-1)

        sampled = (sampled - sampled.mean()) / (sampled.std() + 1e-6)
        gate = 1.0 / (1.0 + np.exp(-beta * sampled))
        return torch.tensor(gate, dtype=torch.float32)


# ============================================================
# Models
# ============================================================

class BaselineNet(nn.Module):
    def __init__(self, in_dim: int = 20, hid: int = 64, out_dim: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid)
        self.fc2 = nn.Linear(hid, hid)
        self.fc3 = nn.Linear(hid, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h)


class NeuralCoherenceNet(nn.Module):
    def __init__(self, in_dim: int = 20, hid: int = 64, out_dim: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid)
        self.fc2 = nn.Linear(hid, hid)
        self.fc3 = nn.Linear(hid, out_dim)

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = h * gate.unsqueeze(0)
        h = F.relu(self.fc2(h))
        h = h * gate.unsqueeze(0)
        return self.fc3(h)


# ============================================================
# Training helpers
# ============================================================

def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor, gate: torch.Tensor | None = None) -> float:
    model.eval()
    with torch.no_grad():
        if gate is None:
            logits = model(X)
        else:
            logits = model(X, gate)
        preds = torch.argmax(logits, dim=1)
        return float((preds == y).float().mean().item())


def train_baseline(
    model: BaselineNet,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
) -> Tuple[List[float], List[float]]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    loss_hist, acc_hist = [], []
    n = len(X_train)
    for _ in range(epochs):
        perm = torch.randperm(n)
        Xp, yp = X_train[perm], y_train[perm]

        running = 0.0
        for i in range(0, n, batch_size):
            xb = Xp[i:i + batch_size]
            yb = yp[i:i + batch_size]
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            running += loss.item() * len(xb)

        loss_hist.append(running / n)
        acc_hist.append(evaluate(model, X_test, y_test))
    return loss_hist, acc_hist


def train_neural_coherence(
    model: NeuralCoherenceNet,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    field: FieldCoupler,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    loss_hist, acc_hist = [], []
    drive_hist, gate_mean_hist = [], []

    n = len(X_train)
    for t in range(epochs):
        drive = field.step(t)
        gate = field.hidden_gate(hidden_dim=64, beta=1.2)
        gate_mean_hist.append(float(gate.mean().item()))
        drive_hist.append(float(drive))

        perm = torch.randperm(n)
        Xp, yp = X_train[perm], y_train[perm]

        running = 0.0
        for i in range(0, n, batch_size):
            xb = Xp[i:i + batch_size]
            yb = yp[i:i + batch_size]
            opt.zero_grad()
            loss = crit(model(xb, gate), yb)
            loss.backward()
            opt.step()
            running += loss.item() * len(xb)

        loss_hist.append(running / n)
        acc_hist.append(evaluate(model, X_test, y_test, gate))

    return loss_hist, acc_hist, drive_hist, gate_mean_hist


# ============================================================
# Experiment runner
# ============================================================

def run_experiment(num_seeds: int = 3, epochs: int = 40, batch_size: int = 256, lr: float = 5e-3) -> None:
    print("=" * 72)
    print("NEURAL COHERENCE ACTIVATION — Seed-of-Life Field Coupled Network")
    print("=" * 72)
    print(f"seeds={num_seeds}, epochs={epochs}, batch={batch_size}, lr={lr}")

    X, y = create_synthetic_task(n_samples=4000, seed=42)
    X_train, y_train = X[:3000], y[:3000]
    X_test, y_test = X[3000:], y[3000:]

    all_loss_base, all_acc_base = [], []
    all_loss_coh, all_acc_coh = [], []
    all_drive, all_gate = [], []

    for s in range(num_seeds):
        print(f"▶ Seed {s + 1}/{num_seeds}")
        torch.manual_seed(100 + s)
        np.random.seed(100 + s)

        reference = BaselineNet()
        init_state = reference.state_dict()

        base = BaselineNet()
        base.load_state_dict(init_state)
        lb, ab = train_baseline(base, X_train, y_train, X_test, y_test, epochs, batch_size, lr)

        coh = NeuralCoherenceNet()
        coh.load_state_dict(init_state)
        field = FieldCoupler(psi_base=27.0, source_gain=0.6)
        lc, ac, drv, gmn = train_neural_coherence(coh, X_train, y_train, X_test, y_test, epochs, batch_size, lr, field)

        all_loss_base.append(lb)
        all_acc_base.append(ab)
        all_loss_coh.append(lc)
        all_acc_coh.append(ac)
        all_drive.append(drv)
        all_gate.append(gmn)

    loss_base = np.array(all_loss_base)
    loss_coh = np.array(all_loss_coh)
    acc_base = np.array(all_acc_base)
    acc_coh = np.array(all_acc_coh)

    print("\n" + "=" * 72)
    print("RESULTS")
    print("=" * 72)
    print(f"Baseline final loss:   {loss_base[:, -1].mean():.6f} ± {loss_base[:, -1].std():.6f}")
    print(f"Coherence final loss:  {loss_coh[:, -1].mean():.6f} ± {loss_coh[:, -1].std():.6f}")
    print(f"Baseline final acc:    {acc_base[:, -1].mean():.4f} ± {acc_base[:, -1].std():.4f}")
    print(f"Coherence final acc:   {acc_coh[:, -1].mean():.4f} ± {acc_coh[:, -1].std():.4f}")

    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(14, 8))

    ax1 = fig.add_subplot(2, 2, 1)
    mb, sb = loss_base.mean(0), loss_base.std(0)
    mc, sc = loss_coh.mean(0), loss_coh.std(0)
    ax1.plot(mb, color="#2c3e50", label="Baseline")
    ax1.fill_between(np.arange(len(mb)), mb - sb, mb + sb, color="#2c3e50", alpha=0.2)
    ax1.plot(mc, color="#c0392b", label="Neural Coherence")
    ax1.fill_between(np.arange(len(mc)), mc - sc, mc + sc, color="#c0392b", alpha=0.2)
    ax1.set_title("Loss (mean ± std)")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2 = fig.add_subplot(2, 2, 2)
    mb2, sb2 = acc_base.mean(0), acc_base.std(0)
    mc2, sc2 = acc_coh.mean(0), acc_coh.std(0)
    ax2.plot(mb2, color="#2c3e50", label="Baseline")
    ax2.fill_between(np.arange(len(mb2)), mb2 - sb2, mb2 + sb2, color="#2c3e50", alpha=0.2)
    ax2.plot(mc2, color="#c0392b", label="Neural Coherence")
    ax2.fill_between(np.arange(len(mc2)), mc2 - sc2, mc2 + sc2, color="#c0392b", alpha=0.2)
    ax2.set_title("Test Accuracy (mean ± std)")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy")
    ax2.grid(alpha=0.25)
    ax2.legend()

    ax3 = fig.add_subplot(2, 2, 3)
    drive = np.array(all_drive).mean(0)
    ax3.plot(drive, color="#8e44ad")
    ax3.axhline(27.0, color="gray", linestyle="--", alpha=0.5)
    ax3.set_title("Harmonic Drive Around Psi=27")
    ax3.set_xlabel("epoch")
    ax3.set_ylabel("drive")
    ax3.grid(alpha=0.25)

    ax4 = fig.add_subplot(2, 2, 4)
    gate_mean = np.array(all_gate).mean(0)
    ax4.plot(gate_mean, color="#16a085")
    ax4.set_title("Mean Neural Gate")
    ax4.set_xlabel("epoch")
    ax4.set_ylabel("sigmoid gate mean")
    ax4.grid(alpha=0.25)

    fig.suptitle("Neurons in a Seed-of-Life Theta Pool", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out = output_dir / "exp_neural_coherence.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\nFigure: {out}")


if __name__ == "__main__":
    run_experiment(num_seeds=3, epochs=40, batch_size=256, lr=5e-3)
