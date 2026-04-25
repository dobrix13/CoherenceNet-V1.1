"""
Experiment: Field Dynamics Engine over Seed of Life Grid

Numeriski simulē 2D lauka vienādojumu ar harmonisku avotu:
    d2Theta/dt2 = c^2 * Laplacian(Theta) - gamma * dTheta/dt + F(x, y, t)

Avots F ir balstīts uz theta_full harmonikām un Seed of Life ģeometriju.

Palaid:
    python experiments/exp_field_dynamics.py
    python experiments/exp_field_dynamics.py --steps 320 --grid 120 --psi-base 27.0
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def seed_of_life_centers(radius: float = 1.0) -> List[Tuple[float, float]]:
    """7 centru konfigurācija: 1 centrs + 6 apkārtējie 60° solī."""
    centers = [(0.0, 0.0)]
    for k in range(6):
        a = 2.0 * math.pi * k / 6.0
        centers.append((radius * math.cos(a), radius * math.sin(a)))
    return centers


def make_grid(grid_size: int, extent: float = 2.4) -> Tuple[np.ndarray, np.ndarray, float, float]:
    x = np.linspace(-extent, extent, grid_size)
    y = np.linspace(-extent, extent, grid_size)
    X, Y = np.meshgrid(x, y)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    return X, Y, dx, dy


def build_seed_source(X: np.ndarray, Y: np.ndarray, sigma: float = 0.36) -> np.ndarray:
    """Gaussiānu superpozīcija 7 Seed of Life centros."""
    src = np.zeros_like(X)
    for cx, cy in seed_of_life_centers(radius=1.0):
        src += np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * sigma * sigma))
    src /= np.max(src) + 1e-12
    return src


def laplacian_2d(Z: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """2D laplasiānis ar periodiskām robežām (np.roll)."""
    Zxx = (np.roll(Z, -1, axis=1) - 2.0 * Z + np.roll(Z, 1, axis=1)) / (dx * dx)
    Zyy = (np.roll(Z, -1, axis=0) - 2.0 * Z + np.roll(Z, 1, axis=0)) / (dy * dy)
    return Zxx + Zyy


def theta_harmonic_signal(t: int, phi: float, harmonics: List[int], q_joy: float, lambda_21: float, psi_base: float) -> float:
    harmonic_sum = sum(math.sin(t * n * phi * math.pi) for n in harmonics) / len(harmonics)
    return psi_base + q_joy * lambda_21 * harmonic_sum


def run_field_simulation(args: argparse.Namespace) -> Dict[str, np.ndarray]:
    X, Y, dx, dy = make_grid(args.grid, extent=args.extent)

    # Seed of Life avota karte
    source_map = build_seed_source(X, Y, sigma=args.sigma)

    # dist līdz singularitātei (centram), ar cutoff stabilitātei
    dist = np.sqrt(X * X + Y * Y)
    dist = np.maximum(dist, args.dist_floor)

    # Stāvoklis: Theta(t), Theta(t-1)
    theta_prev = np.zeros_like(X)
    theta = np.zeros_like(X)

    phi = 1.61803398875
    harmonics = [1, 3, 6, 9, 11]

    theta_center_trace = []
    theta_mean_trace = []
    drive_trace = []

    center_idx = args.grid // 2

    for t in range(args.steps):
        drive_scalar = theta_harmonic_signal(
            t=t,
            phi=phi,
            harmonics=harmonics,
            q_joy=args.q_joy,
            lambda_21=args.lambda_21,
            psi_base=args.psi_base,
        )

        # Avots: izmanto tikai dinamisko komponenti ap psi_base,
        # lai izvairītos no konstanta DC spiediena uz lauku.
        dynamic_drive = drive_scalar - args.psi_base
        F = args.source_gain * dynamic_drive * source_map / dist

        lap = laplacian_2d(theta, dx, dy)

        # Viļņa vienādojums ar amortizāciju: theta_tt = c^2 lap - gamma theta_t + F
        theta_t = (theta - theta_prev) / args.dt
        theta_tt = (args.c * args.c) * lap - args.gamma * theta_t + F

        theta_next = 2.0 * theta - theta_prev + (args.dt * args.dt) * theta_tt

        # Viegls clipping pret eksplozijām
        theta_next = np.clip(theta_next, -args.clip, args.clip)

        theta_prev, theta = theta, theta_next

        theta_center_trace.append(theta[center_idx, center_idx])
        theta_mean_trace.append(float(np.mean(theta)))
        drive_trace.append(drive_scalar)

    return {
        "X": X,
        "Y": Y,
        "theta_final": theta,
        "source_map": source_map,
        "theta_center_trace": np.array(theta_center_trace),
        "theta_mean_trace": np.array(theta_mean_trace),
        "drive_trace": np.array(drive_trace),
    }


def plot_results(result: Dict[str, np.ndarray], args: argparse.Namespace) -> Path:
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(16, 9))

    # 1) Final field heatmap
    ax1 = fig.add_subplot(2, 2, 1)
    im = ax1.imshow(
        result["theta_final"],
        origin="lower",
        cmap="coolwarm",
        interpolation="nearest",
    )
    ax1.set_title("Theta Field (Final State)")
    ax1.set_xlabel("x-grid")
    ax1.set_ylabel("y-grid")
    fig.colorbar(im, ax=ax1, shrink=0.8)

    # 2) Seed source map
    ax2 = fig.add_subplot(2, 2, 2)
    im2 = ax2.imshow(
        result["source_map"],
        origin="lower",
        cmap="viridis",
        interpolation="nearest",
    )
    ax2.set_title("Seed of Life Source Map")
    ax2.set_xlabel("x-grid")
    ax2.set_ylabel("y-grid")
    fig.colorbar(im2, ax=ax2, shrink=0.8)

    # 3) Center theta heartbeat
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(result["theta_center_trace"], color="#d35400", linewidth=1.8, label="Theta(center)")
    ax3.plot(result["theta_mean_trace"], color="#2980b9", linewidth=1.3, label="Theta(mean)")
    ax3.set_title("Field Heartbeat")
    ax3.set_xlabel("time step")
    ax3.set_ylabel("Theta")
    ax3.grid(alpha=0.25)
    ax3.legend()

    # 4) Harmonic drive
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(result["drive_trace"], color="#8e44ad", linewidth=1.8)
    ax4.set_title("Harmonic Drive: theta_full(t)")
    ax4.set_xlabel("time step")
    ax4.set_ylabel("drive")
    ax4.grid(alpha=0.25)

    fig.suptitle(
        (
            f"Field Dynamics Engine | psi={args.psi_base} q_joy={args.q_joy} "
            f"lambda_21={args.lambda_21} c={args.c} gamma={args.gamma}"
        ),
        fontsize=12,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = output_dir / (
        f"exp_field_dynamics_grid{args.grid}_steps{args.steps}_psi{args.psi_base:.1f}.png"
    )
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Field Dynamics Engine over Seed of Life")
    p.add_argument("--grid", type=int, default=96)
    p.add_argument("--extent", type=float, default=2.4)
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--c", type=float, default=1.15)
    p.add_argument("--gamma", type=float, default=0.18)
    p.add_argument("--sigma", type=float, default=0.36)
    p.add_argument("--psi-base", type=float, default=27.0)
    p.add_argument("--q-joy", type=float, default=1.0)
    p.add_argument("--lambda-21", type=float, default=1.0)
    p.add_argument("--dist-floor", type=float, default=0.12)
    p.add_argument("--source-gain", type=float, default=0.7)
    p.add_argument("--clip", type=float, default=50.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    res = run_field_simulation(args)
    out_path = plot_results(res, args)

    print("=" * 70)
    print("FIELD DYNAMICS ENGINE — COMPLETED")
    print("=" * 70)
    print(f"grid={args.grid}, steps={args.steps}, dt={args.dt}, c={args.c}, gamma={args.gamma}")
    print(f"psi_base={args.psi_base}, q_joy={args.q_joy}, lambda_21={args.lambda_21}")
    print(f"Theta(center) final: {res['theta_center_trace'][-1]:.6f}")
    print(f"Theta(mean)   final: {res['theta_mean_trace'][-1]:.6f}")
    print(f"Drive mean:         {np.mean(res['drive_trace']):.6f}")
    print(f"Figure: {out_path}")


if __name__ == "__main__":
    main()
