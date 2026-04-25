"""
Experiment 5: CoherenceNet vs Adam on CIFAR-10

This script compares:
- Baseline CNN + Adam
- Coherence CNN + Adam + CoherenceDynamicsModule + HarmonicOptimizer

Evaluation includes:
- Clean CIFAR-10 test accuracy
- Noisy CIFAR-10 test accuracy (Gaussian perturbation)

Usage examples:
  python experiments/exp_cifar10_coherence.py
  python experiments/exp_cifar10_coherence.py --epochs 12 --label-noise 0.1 --noise-std 0.2
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

# Add parent directory to path for imports
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from core import CoherenceDynamicsModule, HarmonicOptimizer


class AddGaussianNoise:
    """Applies additive Gaussian noise to a tensor image."""

    def __init__(self, std: float = 0.15):
        self.std = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return x
        return x + torch.randn_like(x) * self.std


class SmallCIFARNet(nn.Module):
    """Compact CNN with activation tap for coherence metrics."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        feat = self.features(x)
        feat_flat = feat.flatten(1)
        logits = self.classifier(feat)
        if return_activations:
            return logits, feat_flat
        return logits


class NoisyLabelDataset(Dataset):
    """Wraps CIFAR-10 and injects label noise reproducibly."""

    def __init__(self, base_dataset: datasets.CIFAR10, noise_ratio: float, seed: int):
        self.base_dataset = base_dataset
        self.noise_ratio = max(0.0, min(1.0, noise_ratio))
        self.seed = seed

        self.targets = np.array(base_dataset.targets, dtype=np.int64)
        if self.noise_ratio > 0:
            rng = np.random.default_rng(seed)
            n = len(self.targets)
            n_corrupt = int(self.noise_ratio * n)
            idx = rng.choice(n, size=n_corrupt, replace=False)
            noisy = self.targets.copy()
            random_labels = rng.integers(low=0, high=10, size=n_corrupt)
            noisy[idx] = random_labels
            self.targets = noisy

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int):
        x, _ = self.base_dataset[index]
        y = int(self.targets[index])
        return x, y


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / max(1, total)


def train_baseline_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    running = 0.0
    n_samples = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_n = y.size(0)
        running += loss.item() * batch_n
        n_samples += batch_n

    return running / max(1, n_samples)


def train_coherence_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    harmonic_optimizer: HarmonicOptimizer,
    cdm: CoherenceDynamicsModule,
    criterion: nn.Module,
    device: torch.device,
    global_step_start: int,
) -> Tuple[float, float, int]:
    model.train()
    running = 0.0
    theta_running = 0.0
    n_samples = 0
    n_batches = 0
    global_step = global_step_start

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits, activations = model(x, return_activations=True)
        loss_task = criterion(logits, y)

        # First backward pass exposes gradients used by R_t.
        loss_task.backward(retain_graph=True)

        theta_full, _, _, _, base_theta_tensor = cdm(activations, model, global_step)

        # Coherence-aware objective from existing project pattern.
        loss_total = loss_task - (cdm.lambda_coherence * base_theta_tensor)

        optimizer.zero_grad()
        loss_total.backward()
        harmonic_optimizer.step_with_coherence(theta_full, cdm.psi_base)

        batch_n = y.size(0)
        running += loss_task.item() * batch_n
        theta_running += float(theta_full)
        n_samples += batch_n
        n_batches += 1
        global_step += 1

    mean_loss = running / max(1, n_samples)
    mean_theta = theta_running / max(1, n_batches)
    return mean_loss, mean_theta, global_step


def maybe_subset(dataset: Dataset, subset_size: int | None) -> Dataset:
    if subset_size is None or subset_size <= 0 or subset_size >= len(dataset):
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

    data_root = Path(args.data_dir)
    train_base = datasets.CIFAR10(root=str(data_root), train=True, download=True, transform=train_tf)
    test_clean = datasets.CIFAR10(root=str(data_root), train=False, download=True, transform=clean_test_tf)
    test_noisy = datasets.CIFAR10(root=str(data_root), train=False, download=True, transform=noisy_test_tf)

    train_ds: Dataset
    if args.label_noise > 0:
        train_ds = NoisyLabelDataset(train_base, noise_ratio=args.label_noise, seed=args.seed)
    else:
        train_ds = train_base

    train_ds = maybe_subset(train_ds, args.train_subset)
    test_clean = maybe_subset(test_clean, args.test_subset)
    test_noisy = maybe_subset(test_noisy, args.test_subset)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    clean_loader = DataLoader(
        test_clean,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    noisy_loader = DataLoader(
        test_noisy,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    return train_loader, clean_loader, noisy_loader


def run_experiment(args: argparse.Namespace) -> Dict[str, List[float]]:
    seed_everything(args.seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    train_loader, clean_loader, noisy_loader = build_dataloaders(args)

    base_model = SmallCIFARNet().to(device)
    init_state = copy.deepcopy(base_model.state_dict())

    # Baseline model
    model_a = SmallCIFARNet().to(device)
    model_a.load_state_dict(copy.deepcopy(init_state))
    opt_a = torch.optim.Adam(model_a.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Coherence model
    model_b = SmallCIFARNet().to(device)
    model_b.load_state_dict(copy.deepcopy(init_state))
    opt_b = torch.optim.Adam(model_b.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    cdm = CoherenceDynamicsModule(
        psi_base=args.psi_base,
        lambda_coherence=args.lambda_coherence,
        harmonics=[1, 3, 6, 9, 11],
        exclude_self_similarity=True,
    )
    harmonic_opt = HarmonicOptimizer(opt_b, base_lr=args.lr)

    criterion = nn.CrossEntropyLoss()

    hist: Dict[str, List[float]] = {
        "loss_a": [],
        "loss_b": [],
        "clean_acc_a": [],
        "clean_acc_b": [],
        "noisy_acc_a": [],
        "noisy_acc_b": [],
        "theta_b": [],
    }

    global_step = 0

    for epoch in range(1, args.epochs + 1):
        loss_a = train_baseline_epoch(model_a, train_loader, opt_a, criterion, device)
        loss_b, theta_b, global_step = train_coherence_epoch(
            model_b,
            train_loader,
            opt_b,
            harmonic_opt,
            cdm,
            criterion,
            device,
            global_step_start=global_step,
        )

        clean_a = evaluate(model_a, clean_loader, device)
        clean_b = evaluate(model_b, clean_loader, device)
        noisy_a = evaluate(model_a, noisy_loader, device)
        noisy_b = evaluate(model_b, noisy_loader, device)

        hist["loss_a"].append(loss_a)
        hist["loss_b"].append(loss_b)
        hist["clean_acc_a"].append(clean_a)
        hist["clean_acc_b"].append(clean_b)
        hist["noisy_acc_a"].append(noisy_a)
        hist["noisy_acc_b"].append(noisy_b)
        hist["theta_b"].append(theta_b)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Loss A:{loss_a:.4f} B:{loss_b:.4f} | "
            f"Clean Acc A:{clean_a:.4f} B:{clean_b:.4f} | "
            f"Noisy Acc A:{noisy_a:.4f} B:{noisy_b:.4f} | "
            f"Theta(B):{theta_b:.3f}"
        )

    return hist


def save_outputs(args: argparse.Namespace, hist: Dict[str, List[float]]) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = f"cifar10_e{args.epochs}_ln{args.label_noise}_ns{args.noise_std}_s{args.seed}"

    # Save metrics JSON
    metrics_path = output_dir / f"{stem}.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)

    # Save plots
    epochs = np.arange(1, len(hist["loss_a"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    ax = axes[0]
    ax.plot(epochs, hist["loss_a"], label="Adam", linewidth=2)
    ax.plot(epochs, hist["loss_b"], label="CoherenceNet", linewidth=2)
    ax.set_title("Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CrossEntropy")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(epochs, hist["clean_acc_a"], label="Adam clean", linewidth=2)
    ax.plot(epochs, hist["clean_acc_b"], label="Coherence clean", linewidth=2)
    ax.plot(epochs, hist["noisy_acc_a"], label="Adam noisy", linestyle="--", linewidth=2)
    ax.plot(epochs, hist["noisy_acc_b"], label="Coherence noisy", linestyle="--", linewidth=2)
    ax.set_title("CIFAR-10 Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[2]
    ax.plot(epochs, hist["theta_b"], label="Theta (Coherence)", color="purple", linewidth=2)
    ax.set_title("Theta Evolution")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Theta")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig_path = output_dir / f"{stem}.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved outputs:")
    print(f"- {metrics_path}")
    print(f"- {fig_path}")


def summarize_history(hist: Dict[str, List[float]]) -> Dict[str, float]:
    """Extract compact metrics for cross-run aggregation."""
    return {
        "best_clean_gain_pp": (max(hist["clean_acc_b"]) - max(hist["clean_acc_a"])) * 100,
        "best_noisy_gain_pp": (max(hist["noisy_acc_b"]) - max(hist["noisy_acc_a"])) * 100,
        "final_clean_gain_pp": (hist["clean_acc_b"][-1] - hist["clean_acc_a"][-1]) * 100,
        "final_noisy_gain_pp": (hist["noisy_acc_b"][-1] - hist["noisy_acc_a"][-1]) * 100,
    }


def print_aggregate(run_metrics: List[Dict[str, float]]) -> None:
    """Print mean/std for each aggregated metric across runs."""
    if not run_metrics:
        return

    keys = list(run_metrics[0].keys())
    print("\nAggregate Summary (mean +/- std):")
    for key in keys:
        vals = np.array([m[key] for m in run_metrics], dtype=np.float64)
        mean = float(vals.mean())
        std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        print(f"- {key}: {mean:+.2f} +/- {std:.2f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CoherenceNet vs Adam on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--psi-base", type=float, default=42.0)
    parser.add_argument("--lambda-coherence", type=float, default=0.01)
    parser.add_argument("--label-noise", type=float, default=0.10)
    parser.add_argument("--noise-std", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--train-subset", type=int, default=0)
    parser.add_argument("--test-subset", type=int, default=0)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--num-runs", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 70)
    print("EXPERIMENT 5: CIFAR-10 COHERENCE ROBUSTNESS")
    print("=" * 70)
    print(
        f"Config | epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, "
        f"label_noise={args.label_noise}, noise_std={args.noise_std}, psi={args.psi_base}"
    )

    run_metrics: List[Dict[str, float]] = []

    for run_idx in range(args.num_runs):
        run_args = argparse.Namespace(**vars(args))
        run_args.seed = args.seed + run_idx

        print(f"\n--- Run {run_idx + 1}/{args.num_runs} | seed={run_args.seed} ---")
        hist = run_experiment(run_args)
        save_outputs(run_args, hist)

        summary = summarize_history(hist)
        run_metrics.append(summary)

        print("Run Summary:")
        print(f"- Best clean accuracy gain (Coherence - Adam): {summary['best_clean_gain_pp']:+.2f} pp")
        print(f"- Best noisy accuracy gain (Coherence - Adam): {summary['best_noisy_gain_pp']:+.2f} pp")
        print(f"- Final clean accuracy gain (Coherence - Adam): {summary['final_clean_gain_pp']:+.2f} pp")
        print(f"- Final noisy accuracy gain (Coherence - Adam): {summary['final_noisy_gain_pp']:+.2f} pp")

    print_aggregate(run_metrics)

    if args.num_runs > 1:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        aggregate_path = output_dir / (
            f"cifar10_aggregate_runs{args.num_runs}_e{args.epochs}_ln{args.label_noise}_ns{args.noise_std}_seed{args.seed}.json"
        )
        with aggregate_path.open("w", encoding="utf-8") as f:
            json.dump(run_metrics, f, indent=2)
        print(f"\nSaved aggregate metrics: {aggregate_path}")

    print("=" * 70)


if __name__ == "__main__":
    main()
