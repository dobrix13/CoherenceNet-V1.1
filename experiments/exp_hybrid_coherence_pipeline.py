"""
Experiment: Semantic Field Coherence

Hybrid model that couples:
1) Oracle lexical resonance C(t), D(t) from 68-anchor semantics
2) Seed-of-Life field dynamics around psi=27
3) Neural gate modulation during supervised learning

Run:
    python experiments/exp_semantic_field.py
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
# Oracle-style semantic core (compact)
# ============================================================

FRAGMENTS = {
    "Sadhguru": [
        "feeding ants is an act of unity with all life",
        "every creature is an expression of the same divine consciousness",
        "compassion dissolves the boundary between self and other",
        "giving to the smallest creature touches the infinite",
    ],
    "Hawkins": [
        "love is the organizing principle that transcends fear",
        "consciousness calibrated above two hundred serves life and truth",
        "joy emerges when the mind surrenders to the field of love",
        "service to life resonates at high frequency",
    ],
    "Jung": [
        "nurturing small creatures integrates the shadow",
        "ritual care reflects archetypal integration",
        "the collective unconscious binds humanity to living forms",
        "individuation includes recognition of shared instinct",
    ],
    "Freud": [
        "feeding ants satisfies a narcissistic need for control",
        "the ego projects benevolence to mask aggression",
        "altruism can be sublimation of aggressive drive",
        "the id seeks dominance through safe mastery",
    ],
}

HIGH_RESONANCE_WORDS = {
    "love", "joy", "unity", "peace", "compassion", "awareness", "truth", "grace",
    "gratitude", "infinite", "sacred", "oneness", "wholeness", "wisdom", "healing",
    "surrender", "presence", "light", "harmony", "resonance", "alignment",
    "consciousness", "divine", "openness", "life", "source", "field", "pure",
    "elevates", "reverence", "genuine", "energy", "creation", "being", "beauty",
    "devotion", "awakening", "silence", "service", "freedom", "liberation",
    "coherence", "entanglement", "integration", "order", "unified", "negentropy",
    "virtue", "witness", "eternal", "sage", "goodness", "flow", "meaning",
    "authentic", "resilience", "empathy", "flourishing", "mindful", "shared",
}

LOW_RESONANCE_WORDS = {
    "aggression", "control", "dominance", "ego", "narcissistic", "compensation",
    "fear", "mask", "sublimation", "mastery", "inadequacy", "suppress",
    "selfish", "anxiety", "denial", "projection", "repression", "id",
    "instinct", "drive", "weaker", "manipulation", "destructive", "impulse",
}


def lexical_coherence(text: str) -> Tuple[float, float]:
    toks = [t.strip(".,!?;:'\"").lower() for t in text.split()]
    total = max(1, len(toks))
    high = sum(1 for t in toks if t in HIGH_RESONANCE_WORDS)
    low = sum(1 for t in toks if t in LOW_RESONANCE_WORDS)
    c_t = min(high / total + 0.05, 1.0)
    d_t = min(low / total + max(0.0, 0.95 - c_t), 1.0)
    return c_t, d_t


def build_semantic_stream(epochs: int, seed: int) -> List[Tuple[str, str]]:
    rng = np.random.default_rng(seed)
    items = []
    all_items = []
    for label, texts in FRAGMENTS.items():
        for txt in texts:
            all_items.append((label, txt))
    idx = rng.integers(0, len(all_items), size=epochs)
    for i in idx:
        items.append(all_items[int(i)])
    return items


# ============================================================
# Seed-of-Life field coupler with semantic injection
# ============================================================

def seed_of_life_centers(radius: float = 1.0) -> List[Tuple[float, float]]:
    centers = [(0.0, 0.0)]
    for k in range(6):
        a = 2.0 * math.pi * k / 6.0
        centers.append((radius * math.cos(a), radius * math.sin(a)))
    return centers


class SemanticFieldCoupler:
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

        src = np.zeros_like(self.X)
        for cx, cy in seed_of_life_centers(1.0):
            src += np.exp(-((self.X - cx) ** 2 + (self.Y - cy) ** 2) / (2.0 * sigma * sigma))
        src /= np.max(src) + 1e-12
        self.source = src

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

    def step(self, t: int, c_t: float, d_t: float) -> Tuple[float, float]:
        drive = self.harmonic_drive(t)
        dynamic = drive - self.psi_base

        # Semantic resonance in [0, 1], high for Hawkins/Sadhguru-like text.
        resonance = float(np.clip(c_t * (1.0 - d_t) / 0.25, 0.0, 1.0))

        # Gate the forcing by semantic resonance.
        sem_gain = 0.35 + 1.5 * resonance
        Fsrc = self.source_gain * sem_gain * dynamic * self.source / self.dist

        lap = self._lap(self.theta)
        theta_t = (self.theta - self.theta_prev) / self.dt
        theta_tt = (self.c * self.c) * lap - self.gamma * theta_t + Fsrc

        theta_next = 2.0 * self.theta - self.theta_prev + (self.dt * self.dt) * theta_tt
        theta_next = np.clip(theta_next, -20.0, 20.0)

        self.theta_prev, self.theta = self.theta, theta_next
        return drive, resonance

    def hidden_gate(self, hidden_dim: int, resonance: float, beta_base: float = 1.2) -> torch.Tensor:
        side = int(round(math.sqrt(hidden_dim)))
        if side * side != hidden_dim:
            raise ValueError("hidden_dim must be a perfect square")

        idx = np.linspace(0, self.grid - 1, side).astype(np.int64)
        sampled = self.theta[np.ix_(idx, idx)].reshape(-1)

        sampled = (sampled - sampled.mean()) / (sampled.std() + 1e-6)
        beta = beta_base * (0.6 + 0.5 * resonance)
        raw = 1.0 / (1.0 + np.exp(-beta * sampled))
        # Keep a floor so semantic suppression does not over-close neurons.
        gate = 0.80 + 0.20 * raw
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


class SemanticFieldNet(nn.Module):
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
# Train/eval
# ============================================================

def create_synthetic_task(n_samples: int = 4000, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n_samples, 20, generator=g)
    y = (X[:, 0] + X[:, 1] > 0).long()
    return X, y


def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor, gate: torch.Tensor | None = None) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(X) if gate is None else model(X, gate)
        preds = torch.argmax(logits, dim=1)
        return float((preds == y).float().mean().item())


def train_baseline(model: BaselineNet, Xtr: torch.Tensor, ytr: torch.Tensor, Xte: torch.Tensor, yte: torch.Tensor, epochs: int, batch: int, lr: float) -> Tuple[List[float], List[float]]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    n = len(Xtr)
    losses, accs = [], []

    for _ in range(epochs):
        perm = torch.randperm(n)
        Xp, yp = Xtr[perm], ytr[perm]
        run = 0.0
        for i in range(0, n, batch):
            xb = Xp[i:i + batch]
            yb = yp[i:i + batch]
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            run += loss.item() * len(xb)
        losses.append(run / n)
        accs.append(evaluate(model, Xte, yte))
    return losses, accs


def train_semantic_field(
    model: SemanticFieldNet,
    Xtr: torch.Tensor,
    ytr: torch.Tensor,
    Xte: torch.Tensor,
    yte: torch.Tensor,
    epochs: int,
    batch: int,
    lr: float,
    field: SemanticFieldCoupler,
    stream: List[Tuple[str, str]],
    warmup_epochs: int = 10,
) -> Tuple[List[float], List[float], Dict[str, List[float]]]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    n = len(Xtr)

    losses, accs = [], []
    logs = {
        "drive": [],
        "resonance": [],
        "c_t": [],
        "d_t": [],
        "gate_mean": [],
        "label_id": [],
    }
    label_map = {"Hawkins": 3, "Sadhguru": 2, "Jung": 1, "Freud": 0}

    for t in range(epochs):
        lbl, txt = stream[t]
        c_t, d_t = lexical_coherence(txt)
        drive, resonance = field.step(t, c_t=c_t, d_t=d_t)
        gate_field = field.hidden_gate(hidden_dim=64, resonance=resonance, beta_base=1.2)
        # Warmup: gradually increase semantic-field influence.
        alpha = min(1.0, (t + 1) / max(1, warmup_epochs))
        gate = (1.0 - alpha) * torch.ones_like(gate_field) + alpha * gate_field

        logs["drive"].append(drive)
        logs["resonance"].append(resonance)
        logs["c_t"].append(c_t)
        logs["d_t"].append(d_t)
        logs["gate_mean"].append(float(gate.mean().item()))
        logs["label_id"].append(label_map.get(lbl, 0))

        perm = torch.randperm(n)
        Xp, yp = Xtr[perm], ytr[perm]

        run = 0.0
        for i in range(0, n, batch):
            xb = Xp[i:i + batch]
            yb = yp[i:i + batch]
            opt.zero_grad()
            loss = crit(model(xb, gate), yb)
            loss.backward()
            opt.step()
            run += loss.item() * len(xb)

        losses.append(run / n)
        accs.append(evaluate(model, Xte, yte, gate))

    return losses, accs, logs


# ============================================================
# Main experiment
# ============================================================

def run_experiment(num_seeds: int = 3, epochs: int = 40, batch_size: int = 256, lr: float = 5e-3) -> None:
    print("=" * 76)
    print("SEMANTIC FIELD HYBRID — Oracle C(t),D(t) + Seed Field + Neural Gate")
    print("=" * 76)
    print(f"seeds={num_seeds}, epochs={epochs}, batch={batch_size}, lr={lr}")

    X, y = create_synthetic_task(n_samples=4000, seed=42)
    Xtr, ytr = X[:3000], y[:3000]
    Xte, yte = X[3000:], y[3000:]

    lb_all, ab_all = [], []
    ls_all, as_all = [], []
    log_all = []

    for s in range(num_seeds):
        print(f"▶ Seed {s + 1}/{num_seeds}")
        torch.manual_seed(200 + s)
        np.random.seed(200 + s)

        ref = BaselineNet()
        init = ref.state_dict()

        base = BaselineNet()
        base.load_state_dict(init)
        lb, ab = train_baseline(base, Xtr, ytr, Xte, yte, epochs, batch_size, lr)

        sem = SemanticFieldNet()
        sem.load_state_dict(init)
        field = SemanticFieldCoupler(psi_base=27.0, source_gain=0.6)
        stream = build_semantic_stream(epochs=epochs, seed=900 + s)
        ls, ac, logs = train_semantic_field(
            sem, Xtr, ytr, Xte, yte, epochs, batch_size, lr, field, stream, warmup_epochs=10
        )

        lb_all.append(lb)
        ab_all.append(ab)
        ls_all.append(ls)
        as_all.append(ac)
        log_all.append(logs)

    lb_arr, ab_arr = np.array(lb_all), np.array(ab_all)
    ls_arr, as_arr = np.array(ls_all), np.array(as_all)

    print("\n" + "=" * 76)
    print("RESULTS")
    print("=" * 76)
    print(f"Baseline final loss:      {lb_arr[:, -1].mean():.6f} ± {lb_arr[:, -1].std():.6f}")
    print(f"Semantic-Field final loss:{ls_arr[:, -1].mean():.6f} ± {ls_arr[:, -1].std():.6f}")
    print(f"Baseline final acc:       {ab_arr[:, -1].mean():.4f} ± {ab_arr[:, -1].std():.4f}")
    print(f"Semantic-Field final acc: {as_arr[:, -1].mean():.4f} ± {as_arr[:, -1].std():.4f}")

    # Mean logs across seeds
    drive = np.mean(np.array([np.array(d["drive"]) for d in log_all]), axis=0)
    resonance = np.mean(np.array([np.array(d["resonance"]) for d in log_all]), axis=0)
    c_t = np.mean(np.array([np.array(d["c_t"]) for d in log_all]), axis=0)
    d_t = np.mean(np.array([np.array(d["d_t"]) for d in log_all]), axis=0)
    gate_mean = np.mean(np.array([np.array(d["gate_mean"]) for d in log_all]), axis=0)

    out_dir = Path(__file__).parent.parent / "results"
    out_dir.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(16, 10))

    ax1 = fig.add_subplot(2, 3, 1)
    m, s = lb_arr.mean(0), lb_arr.std(0)
    ax1.plot(m, color="#2c3e50", label="Baseline")
    ax1.fill_between(np.arange(len(m)), m - s, m + s, color="#2c3e50", alpha=0.2)
    m2, s2 = ls_arr.mean(0), ls_arr.std(0)
    ax1.plot(m2, color="#c0392b", label="Semantic-Field")
    ax1.fill_between(np.arange(len(m2)), m2 - s2, m2 + s2, color="#c0392b", alpha=0.2)
    ax1.set_title("Loss (mean ± std)")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2 = fig.add_subplot(2, 3, 2)
    a1, b1 = ab_arr.mean(0), ab_arr.std(0)
    a2, b2 = as_arr.mean(0), as_arr.std(0)
    ax2.plot(a1, color="#2c3e50", label="Baseline")
    ax2.fill_between(np.arange(len(a1)), a1 - b1, a1 + b1, color="#2c3e50", alpha=0.2)
    ax2.plot(a2, color="#c0392b", label="Semantic-Field")
    ax2.fill_between(np.arange(len(a2)), a2 - b2, a2 + b2, color="#c0392b", alpha=0.2)
    ax2.set_title("Test Accuracy (mean ± std)")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy")
    ax2.grid(alpha=0.25)
    ax2.legend()

    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(drive, color="#8e44ad")
    ax3.axhline(27.0, color="gray", linestyle="--", alpha=0.5)
    ax3.set_title("Harmonic Drive Around Psi=27")
    ax3.set_xlabel("epoch")
    ax3.set_ylabel("drive")
    ax3.grid(alpha=0.25)

    ax4 = fig.add_subplot(2, 3, 4)
    ax4.plot(c_t, color="#27ae60", label="C(t)")
    ax4.plot(d_t, color="#e74c3c", label="D(t)")
    ax4.plot(resonance, color="#2980b9", label="semantic resonance")
    ax4.set_title("Oracle Metrics Stream")
    ax4.set_xlabel("epoch")
    ax4.set_ylabel("value")
    ax4.grid(alpha=0.25)
    ax4.legend()

    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(gate_mean, color="#16a085")
    ax5.set_title("Mean Neural Gate")
    ax5.set_xlabel("epoch")
    ax5.set_ylabel("gate mean")
    ax5.grid(alpha=0.25)

    ax6 = fig.add_subplot(2, 3, 6)
    ax6.bar(
        ["Baseline", "Semantic-Field"],
        [ab_arr[:, -1].mean(), as_arr[:, -1].mean()],
        yerr=[ab_arr[:, -1].std(), as_arr[:, -1].std()],
        capsize=5,
        color=["#2c3e50", "#c0392b"],
        alpha=0.8,
    )
    ax6.set_title("Final Accuracy")
    ax6.set_ylabel("accuracy")
    ax6.grid(alpha=0.25, axis="y")

    fig.suptitle("exp_semantic_field: Oracle-guided Field Gating", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out = out_dir / "exp_semantic_field.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"Figure: {out}")


if __name__ == "__main__":
    run_experiment(num_seeds=3, epochs=40, batch_size=256, lr=5e-3)
