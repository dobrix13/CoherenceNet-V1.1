"""
Experiment 6: CoherenceNet Vision Prototype on CIFAR-10.

This prototype compares a standard CNN against a theta-aware CNN built with:
- psi_base=27.0
- channel plan [27, 54, 108]
- ThetaAwareConv2d filters

The goal is to test whether coherence-aware filter scaling improves robustness
under label corruption and noisy evaluation.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from core import CoherenceDynamicsModule, HarmonicOptimizer, HexaMirrorEngine


MIRROR_EMA_ALPHA = 0.1
MIRROR_COOLDOWN_STEPS = 50


@dataclass(frozen=True)
class V2MirrorConfig:
    """Experimental V2.0 HexaMirror configuration scaffold."""

    use_hexa_mirror: bool
    lambda_mirror: float
    mirror_threshold_high: float
    mirror_threshold_low: float
    mirror_warmup_epochs: int
    ablation_mode: str


class AddGaussianNoise:
    """Applies additive Gaussian noise to a tensor image."""

    def __init__(self, std: float = 0.15):
        self.std = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return x
        return x + torch.randn_like(x) * self.std


class StandardVisionNet(nn.Module):
    """Standard CNN baseline with the same 27-based channel plan."""

    def __init__(self, channels: Tuple[int, int, int] = (27, 54, 108), num_classes: int = 10):
        super().__init__()
        c1, c2, c3 = channels
        self.channels = channels
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3, c2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(c2, num_classes),
        )

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        feat = self.features(x)
        activations = feat.flatten(1)
        logits = self.head(feat)
        if return_activations:
            return logits, activations
        return logits


class ThetaAwareVisionNetV2(nn.Module):
    """Vision model with optional HexaMirrorEngine latent processing."""

    def __init__(
        self,
        v2_config: V2MirrorConfig,
        input_channels: int = 3,
        channels: Tuple[int, int, int] = (27, 54, 108),
        num_classes: int = 10,
        psi_base: float = 27.0,
    ):
        super().__init__()

        c1, c2, c3 = channels
        self.channels = channels
        self.use_hexa_mirror = v2_config.use_hexa_mirror
        self.conv1 = nn.Conv2d(input_channels, c1, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(c3)

        self.psi_base = psi_base
        self.head = nn.Sequential(
            nn.Linear(c3, c2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(c2, num_classes),
        )

        if self.use_hexa_mirror:
            self.mirror_engine = HexaMirrorEngine(in_features=c3, proj_dim=27)
            self.mirror_head = nn.Sequential(
                nn.Linear(27, c2),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.2),
                nn.Linear(c2, num_classes),
            )
        else:
            self.mirror_engine = None
            self.mirror_head = None

    def set_theta(self, theta: float) -> None:
        """Compatibility shim for the existing training loop."""
        self.theta_smoothed = theta

    def forward(
        self,
        x: torch.Tensor,
        return_activations: bool = False,
        apply_hard_gate: bool = False,
        soft_attenuation: float = 1.0,
    ):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.adaptive_avg_pool2d(x, (1, 1))

        original_activations = x.flatten(1)

        if self.use_hexa_mirror:
            mirror_repr, mirror_dist = self.mirror_engine(
                original_activations,
                apply_hard_gate=apply_hard_gate,
                soft_attenuation=soft_attenuation,
            )
            logits = self.mirror_head(mirror_repr)
        else:
            logits = self.head(original_activations)
            mirror_dist = original_activations.new_tensor(0.0)

        if return_activations:
            return logits, original_activations, mirror_dist
        return logits, original_activations, mirror_dist


class NoisyLabelDataset(Dataset):
    """Wrap CIFAR-10 and inject label noise reproducibly."""

    def __init__(self, base_dataset: datasets.CIFAR10, noise_ratio: float, seed: int):
        self.base_dataset = base_dataset
        self.targets = np.array(base_dataset.targets, dtype=np.int64)

        noise_ratio = max(0.0, min(1.0, noise_ratio))
        if noise_ratio > 0:
            rng = np.random.default_rng(seed)
            n_corrupt = int(len(self.targets) * noise_ratio)
            indices = rng.choice(len(self.targets), size=n_corrupt, replace=False)
            corrupt = rng.integers(0, 10, size=n_corrupt)
            self.targets[indices] = corrupt

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int):
        x, _ = self.base_dataset[index]
        return x, int(self.targets[index])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_subset(dataset: Dataset, subset_size: int) -> Dataset:
    if subset_size <= 0 or subset_size >= len(dataset):
        return dataset
    return Subset(dataset, list(range(subset_size)))


def build_dataloaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader, DataLoader]:
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    clean_test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    noisy_test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        AddGaussianNoise(std=args.noise_std),
    ])

    root = Path(args.data_dir)
    train_base = datasets.CIFAR10(root=str(root), train=True, download=True, transform=train_tf)
    test_clean = datasets.CIFAR10(root=str(root), train=False, download=True, transform=clean_test_tf)
    test_noisy = datasets.CIFAR10(root=str(root), train=False, download=True, transform=noisy_test_tf)

    train_ds: Dataset = NoisyLabelDataset(train_base, noise_ratio=args.label_noise, seed=args.seed)
    train_ds = maybe_subset(train_ds, args.train_subset)
    test_clean = maybe_subset(test_clean, args.test_subset)
    test_noisy = maybe_subset(test_noisy, args.test_subset)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory)
    clean_loader = DataLoader(test_clean, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)
    noisy_loader = DataLoader(test_noisy, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)
    return train_loader, clean_loader, noisy_loader


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            outputs = model(x)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / max(1, total)


def train_baseline_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, criterion: nn.Module, device: torch.device) -> float:
    model.train()
    running_loss = 0.0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * y.size(0)
        total += y.size(0)
    return running_loss / max(1, total)


def train_coherence_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    harmonic_optimizer: HarmonicOptimizer,
    cdm: CoherenceDynamicsModule,
    criterion: nn.Module,
    device: torch.device,
    step_start: int,
    epoch_idx: int,
    v2_config: V2MirrorConfig,
    v2_state: Dict[str, float | bool | int],
) -> Tuple[float, Dict[str, float], int, Dict[str, float | bool | int]]:
    model.train()
    running_loss = 0.0
    theta_sum = 0.0
    ema_dist_sum = 0.0
    trigger_request_sum = 0.0
    actual_gate_sum = 0.0
    gate_mean_sum = 0.0
    mirror_loss_sum = 0.0
    c_sum = 0.0
    r_sum = 0.0
    d_sum = 0.0
    total = 0
    n_batches = 0
    step_t = step_start
    ablation_mode = v2_config.ablation_mode
    penalty_enabled = ablation_mode in {"full", "no_hack", "hard_gate", "soft_gate"}
    trigger_enabled = ablation_mode in {"full", "no_penalty", "hard_gate", "soft_gate", "no_hack"}
    hard_gate_enabled = ablation_mode in {"full", "hard_gate"}
    soft_gate_enabled = ablation_mode == "soft_gate"

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        is_hacking_now = bool(v2_state["is_hacking"])
        wanted_to_hack = int(is_hacking_now)
        if soft_gate_enabled:
            if is_hacking_now:
                soft_attenuation = max(
                    0.0,
                    1.0 - (float(v2_state["ema_dist"]) / max(1e-8, v2_config.mirror_threshold_high)),
                )
            else:
                soft_attenuation = 1.0
            apply_hard_gate = False
            actually_applied_gate = False
        elif hard_gate_enabled:
            apply_hard_gate = is_hacking_now
            soft_attenuation = 0.0 if apply_hard_gate else 1.0
            actually_applied_gate = bool(apply_hard_gate)
        else:
            apply_hard_gate = False
            soft_attenuation = 1.0
            actually_applied_gate = False

        optimizer.zero_grad()
        logits, activations, mirror_dist = model(
            x,
            return_activations=True,
            apply_hard_gate=apply_hard_gate,
            soft_attenuation=soft_attenuation,
        )
        loss_task = criterion(logits, y)
        loss_task.backward(retain_graph=True)

        theta_full, c_t, r_t, d_t, base_theta_tensor = cdm(activations, model, step_t)
        model.set_theta(theta_full)
        loss_total = loss_task - (cdm.lambda_coherence * base_theta_tensor)

        if v2_config.use_hexa_mirror and penalty_enabled and epoch_idx >= v2_config.mirror_warmup_epochs:
            mirror_penalty = v2_config.lambda_mirror * mirror_dist
            loss_total = loss_total + mirror_penalty
        else:
            mirror_penalty = mirror_dist.new_tensor(0.0)

        mirror_dist_value = float(mirror_dist.detach().item())
        v2_state["ema_dist"] = ((1.0 - MIRROR_EMA_ALPHA) * float(v2_state["ema_dist"])) + (MIRROR_EMA_ALPHA * mirror_dist_value)

        if not v2_config.use_hexa_mirror:
            v2_state["is_hacking"] = False
            v2_state["cooldown_counter"] = 0
        elif not trigger_enabled:
            v2_state["is_hacking"] = False
            v2_state["cooldown_counter"] = 0
        elif epoch_idx < v2_config.mirror_warmup_epochs:
            v2_state["is_hacking"] = False
        else:
            if v2_state["cooldown_counter"] > 0:
                v2_state["cooldown_counter"] -= 1

            if not v2_state["is_hacking"] and v2_state["cooldown_counter"] <= 0:
                if float(v2_state["ema_dist"]) > v2_config.mirror_threshold_high:
                    v2_state["is_hacking"] = True

            if v2_state["is_hacking"]:
                if float(v2_state["ema_dist"]) < v2_config.mirror_threshold_low:
                    v2_state["is_hacking"] = False
                    v2_state["cooldown_counter"] = MIRROR_COOLDOWN_STEPS

        optimizer.zero_grad()
        loss_total.backward()
        harmonic_optimizer.step_with_coherence(theta_full, cdm.psi_base)

        batch_size = y.size(0)
        running_loss += loss_task.item() * batch_size
        theta_sum += float(theta_full)
        ema_dist_sum += float(v2_state["ema_dist"])
        trigger_request_sum += float(wanted_to_hack)
        actual_gate_sum += float(int(actually_applied_gate))
        gate_mean_sum += float(soft_attenuation)
        mirror_loss_sum += float(mirror_penalty.detach().item())
        c_sum += c_t
        r_sum += r_t
        d_sum += d_t
        total += batch_size
        n_batches += 1
        step_t += 1

    metrics = {
        "theta": theta_sum / max(1, n_batches),
        "ema_dist": ema_dist_sum / max(1, n_batches),
        "trigger_request_rate": trigger_request_sum / max(1, n_batches),
        "actual_gate_rate": actual_gate_sum / max(1, n_batches),
        "gate_mean": gate_mean_sum / max(1, n_batches),
        "loss_mirror": mirror_loss_sum / max(1, n_batches),
        "c_t": c_sum / max(1, n_batches),
        "r_t": r_sum / max(1, n_batches),
        "d_t": d_sum / max(1, n_batches),
    }
    next_state = dict(v2_state)
    return running_loss / max(1, total), metrics, step_t, next_state


def save_outputs(args: argparse.Namespace, history: Dict[str, List[float]]) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"cifar_vision_e{args.epochs}_ln{args.label_noise}_ns{args.noise_std}_psi{args.psi_base}_s{args.seed}"

    metrics_path = output_dir / f"{stem}.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    telemetry = {
        "v2_ema_dist_history": history["v2_ema_dist_history"],
        "v2_trigger_request_rate_history": history["v2_trigger_request_rate_history"],
        "v2_actual_gate_rate_history": history["v2_actual_gate_rate_history"],
        "v2_gate_mean_history": history["v2_gate_mean_history"],
        "v2_loss_mirror_history": history["v2_loss_mirror_history"],
    }
    telemetry_path = output_dir / "exp_v2_telemetry.json"
    with telemetry_path.open("w", encoding="utf-8") as handle:
        json.dump(telemetry, handle, indent=2)

    epochs = np.arange(1, len(history["loss_a"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    ax = axes[0, 0]
    ax.plot(epochs, history["loss_a"], label="Standard CNN", linewidth=2)
    ax.plot(epochs, history["loss_b"], label="ThetaAware CNN", linewidth=2)
    ax.set_title("Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CrossEntropy")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(epochs, history["clean_acc_a"], label="Standard clean", linewidth=2)
    ax.plot(epochs, history["clean_acc_b"], label="ThetaAware clean", linewidth=2)
    ax.plot(epochs, history["noisy_acc_a"], label="Standard noisy", linestyle="--", linewidth=2)
    ax.plot(epochs, history["noisy_acc_b"], label="ThetaAware noisy", linestyle="--", linewidth=2)
    ax.set_title("CIFAR-10 Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(epochs, history["theta_b"], label="Theta", color="purple", linewidth=2)
    ax.set_title("Theta Evolution")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Theta")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    stress_line = ax.plot(
        epochs,
        history["v2_ema_dist_history"],
        color="#c0392b",
        linewidth=2.4,
        label="EMA Distance",
    )
    ax.set_title("V2 Internal Dynamics")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("EMA Distance", color="#c0392b")
    ax.tick_params(axis="y", labelcolor="#c0392b")
    ax.grid(alpha=0.3)

    ax_r = ax.twinx()
    trigger_percent = 100.0 * np.array(history["v2_trigger_request_rate_history"], dtype=np.float64)
    trigger_line = ax_r.plot(
        epochs,
        trigger_percent,
        color="#2980b9",
        linewidth=2.2,
        linestyle="--",
        label="Stress Trigger (Wanted to Hack) %",
    )
    ax_r.set_ylabel("Stress Trigger %", color="#2980b9")
    ax_r.tick_params(axis="y", labelcolor="#2980b9")

    aux_ax = ax.inset_axes([0.08, 0.58, 0.34, 0.28])
    aux_ax.plot(epochs, history["v2_gate_mean_history"], color="#16a085", linewidth=1.6)
    aux_ax.set_title("Gate Mean", fontsize=9)
    aux_ax.tick_params(labelsize=8)
    aux_ax.grid(alpha=0.2)

    aux_ax2 = ax.inset_axes([0.56, 0.58, 0.34, 0.28])
    aux_ax2.plot(epochs, history["v2_loss_mirror_history"], color="#8e44ad", linewidth=1.6)
    aux_ax2.set_title("Mirror Loss", fontsize=9)
    aux_ax2.tick_params(labelsize=8)
    aux_ax2.grid(alpha=0.2)

    lines = stress_line + trigger_line
    labels = [line.get_label() for line in lines]
    ax.legend(lines, labels, loc="upper left")

    fig.suptitle("CoherenceNet CIFAR Comparison with V2 HexaMirror Telemetry", fontsize=14)
    fig.tight_layout()
    fig_path = output_dir / f"{stem}.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")

    comparison_path = output_dir / "exp_v2_full_comparison.png"
    fig.savefig(comparison_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved outputs:")
    print(f"- {metrics_path}")
    print(f"- {telemetry_path}")
    print(f"- {fig_path}")
    print(f"- {comparison_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CoherenceNet vision prototype on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--psi-base", type=float, default=27.0)
    parser.add_argument("--lambda-coherence", type=float, default=0.01)
    parser.add_argument("--label-noise", type=float, default=0.1)
    parser.add_argument("--noise-std", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--train-subset", type=int, default=12000)
    parser.add_argument("--test-subset", type=int, default=3000)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument(
        "--use-hexa-mirror",
        action="store_true",
        help="Enable the experimental V2.0 HexaMirrorEngine path. If disabled, V1.1 baseline behavior is used.",
    )
    parser.add_argument(
        "--lambda-mirror",
        type=float,
        default=0.05,
        help="Penalty weight for the future mirror stress metric (dist).",
    )
    parser.add_argument(
        "--mirror-threshold-high",
        type=float,
        default=2.5,
        help="Upper threshold for the future Hack -1 trigger.",
    )
    parser.add_argument(
        "--mirror-threshold-low",
        type=float,
        default=1.5,
        help="Lower threshold for future hysteresis cooldown.",
    )
    parser.add_argument(
        "--mirror-warmup-epochs",
        type=int,
        default=5,
        help="Epoch warmup before future mirror stress terms can activate.",
    )
    parser.add_argument(
        "--ablation-mode",
        type=str,
        choices=["full", "no_hack", "no_penalty", "hard_gate", "soft_gate"],
        default="full",
        help="Experimental V2.0 ablation selector.",
    )
    return parser.parse_args()


def main(args: argparse.Namespace, v2_config: V2MirrorConfig) -> None:
    seed_everything(args.seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print("=" * 70)
    print("EXPERIMENT 6: COHERENCENET VISION")
    print("=" * 70)
    print(
        f"Config | epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, "
        f"psi={args.psi_base}, label_noise={args.label_noise}, noise_std={args.noise_std}"
    )
    print(
        f"V2 Mirror Config | enabled={v2_config.use_hexa_mirror}, mode={v2_config.ablation_mode}, "
        f"lambda_mirror={v2_config.lambda_mirror}, thr_high={v2_config.mirror_threshold_high}, "
        f"thr_low={v2_config.mirror_threshold_low}, warmup={v2_config.mirror_warmup_epochs}"
    )
    print(f"Using device: {device}")

    train_loader, clean_loader, noisy_loader = build_dataloaders(args)

    baseline = StandardVisionNet().to(device)
    init_state = copy.deepcopy(baseline.state_dict())

    model_a = StandardVisionNet().to(device)
    model_a.load_state_dict(copy.deepcopy(init_state))
    opt_a = torch.optim.Adam(model_a.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    model_b = ThetaAwareVisionNetV2(v2_config=v2_config, psi_base=args.psi_base).to(device)
    model_b.load_state_dict(copy.deepcopy(init_state), strict=False)
    opt_b = torch.optim.Adam(model_b.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    cdm = CoherenceDynamicsModule(
        psi_base=args.psi_base,
        lambda_coherence=args.lambda_coherence,
        exclude_self_similarity=True,
    )
    harmonic_opt = HarmonicOptimizer(opt_b, base_lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    history: Dict[str, List[float]] = {
        "loss_a": [],
        "loss_b": [],
        "clean_acc_a": [],
        "clean_acc_b": [],
        "noisy_acc_a": [],
        "noisy_acc_b": [],
        "theta_b": [],
        "ema_dist_b": [],
        "trigger_request_b": [],
        "actual_gate_b": [],
        "v2_ema_dist_history": [],
        "v2_trigger_request_rate_history": [],
        "v2_actual_gate_rate_history": [],
        "v2_gate_mean_history": [],
        "v2_loss_mirror_history": [],
    }

    step_t = 0
    v2_state: Dict[str, float | bool | int] = {
        "ema_dist": 0.0,
        "is_hacking": False,
        "cooldown_counter": 0,
    }
    for epoch in range(1, args.epochs + 1):
        loss_a = train_baseline_epoch(model_a, train_loader, opt_a, criterion, device)
        loss_b, epoch_metrics, step_t, v2_state = train_coherence_epoch(
            model_b,
            train_loader,
            opt_b,
            harmonic_opt,
            cdm,
            criterion,
            device,
            step_t,
            epoch,
            v2_config,
            v2_state,
        )

        clean_a = evaluate(model_a, clean_loader, device)
        clean_b = evaluate(model_b, clean_loader, device)
        noisy_a = evaluate(model_a, noisy_loader, device)
        noisy_b = evaluate(model_b, noisy_loader, device)

        history["loss_a"].append(loss_a)
        history["loss_b"].append(loss_b)
        history["clean_acc_a"].append(clean_a)
        history["clean_acc_b"].append(clean_b)
        history["noisy_acc_a"].append(noisy_a)
        history["noisy_acc_b"].append(noisy_b)
        history["theta_b"].append(epoch_metrics["theta"])
        history["ema_dist_b"].append(epoch_metrics["ema_dist"])
        history["trigger_request_b"].append(epoch_metrics["trigger_request_rate"])
        history["actual_gate_b"].append(epoch_metrics["actual_gate_rate"])
        history["v2_ema_dist_history"].append(epoch_metrics["ema_dist"])
        history["v2_trigger_request_rate_history"].append(epoch_metrics["trigger_request_rate"])
        history["v2_actual_gate_rate_history"].append(epoch_metrics["actual_gate_rate"])
        history["v2_gate_mean_history"].append(epoch_metrics["gate_mean"])
        history["v2_loss_mirror_history"].append(epoch_metrics["loss_mirror"])

        print(
            f"Epoch {epoch:02d}/{args.epochs} | Loss A:{loss_a:.4f} B:{loss_b:.4f} | "
            f"Clean A:{clean_a:.4f} B:{clean_b:.4f} | "
            f"Noisy A:{noisy_a:.4f} B:{noisy_b:.4f} | Theta:{epoch_metrics['theta']:.3f} | "
            f"C:{epoch_metrics['c_t']:.3f} R:{epoch_metrics['r_t']:.3f} D:{epoch_metrics['d_t']:.3f} | "
            f"EmaDist:{epoch_metrics['ema_dist']:.3f} "
            f"WantedHack:{epoch_metrics['trigger_request_rate']:.2f} "
            f"ActualGate:{epoch_metrics['actual_gate_rate']:.2f}"
        )

    save_outputs(args, history)

    print("\nSummary:")
    print(f"- Best clean gain: {(max(history['clean_acc_b']) - max(history['clean_acc_a'])) * 100:+.2f} pp")
    print(f"- Best noisy gain: {(max(history['noisy_acc_b']) - max(history['noisy_acc_a'])) * 100:+.2f} pp")
    print("=" * 70)


if __name__ == "__main__":
    args = parse_args()
    v2_config = V2MirrorConfig(
        use_hexa_mirror=args.use_hexa_mirror,
        lambda_mirror=args.lambda_mirror,
        mirror_threshold_high=args.mirror_threshold_high,
        mirror_threshold_low=args.mirror_threshold_low,
        mirror_warmup_epochs=args.mirror_warmup_epochs,
        ablation_mode=args.ablation_mode,
    )
    main(args, v2_config)