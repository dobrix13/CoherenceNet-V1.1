"""
Coherence Dynamics Module (CDM): Core inference engine for CoherenceNet.

This module computes three internal network states (C_t, R_t, D_t) that measure:
- C(t): Representation coherence via cosine similarity
- R(t): Gradient stability and changes
- D(t): Activation entropy via KL divergence

The forward pass applies logarithmic stabilization to prevent gradient explosions
while maintaining quasi-periodic harmonic modulation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple


class CoherenceDynamicsModule(nn.Module):
    """
    Computes coherence-based learning dynamics using harmonic modulation.
    
    Args:
        psi_base (float): Additive baseline for theta scaling. Default: 1.0
            Set higher (e.g. 42.0) only when studying high-inertia regime effects.
        lambda_coherence (float): Weight for coherence loss term. Default: 0.01
        phi (float): Golden ratio for quasi-periodic schedules. Default: 1.61803398875
        harmonics (list): Multi-scale harmonic frequencies. Default: [1, 3, 6, 9, 11]
    """
    
    def __init__(
        self,
        psi_base: float = 1.0,
        lambda_coherence: float = 0.01,
        phi: float = 1.61803398875,
        harmonics: list = None,
        exclude_self_similarity: bool = False,
    ):
        super().__init__()
        
        self.psi_base = psi_base
        self.lambda_coherence = lambda_coherence
        self.phi = phi
        self.harmonics = harmonics if harmonics is not None else [1, 3, 6, 9, 11]
        self.exclude_self_similarity = exclude_self_similarity
        self.epsilon = 1e-8
        
        # Internal state buffers for stability metrics
        self.ema_grad_norm = None  # Exponential moving average of gradient norm
        self.ema_theta = None      # Exponential moving average of theta
        
    def compute_C_t(self, activations: torch.Tensor) -> torch.Tensor:
        """
        Compute C(t): Representation Similarity via normalized cosine activation matrix.
        
        High C(t) indicates internal coherence; low C(t) suggests divergence.
        
        Args:
            activations (torch.Tensor): Shape (batch_size, hidden_dim)
            
        Returns:
            torch.Tensor: Scalar coherence metric in [0, 1]
        """
        # L2 normalize each activation vector
        h_norm = F.normalize(activations, p=2, dim=1)
        
        # Compute pairwise cosine similarities
        similarity_matrix = torch.matmul(h_norm, h_norm.t())
        
        if not self.exclude_self_similarity:
            # Legacy behavior: include self-similarity diagonal.
            return torch.mean(similarity_matrix)

        # Pure cross-coherence: exclude diagonal 1.0 values.
        n = activations.size(0)
        if n <= 1:
            return torch.tensor(1.0, device=activations.device, dtype=activations.dtype)

        sum_off_diagonal = torch.sum(similarity_matrix) - similarity_matrix.diag().sum()
        return sum_off_diagonal / (n * (n - 1))
    
    def compute_R_t(self, model: nn.Module, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """
        Compute R(t): Gradient Stability metric.
        
        R(t) measures how stable gradients are (inverse of gradient variance).
        High R_t = stable gradients; Low R_t = noisy/chaotic gradients.
        
        Args:
            model (nn.Module): Network to extract gradients from
            
        Returns:
            torch.Tensor: Stability metric, clamped to [0.1, 10.0]
        """
        # Compute current total gradient norm
        total_norm = sum(
            p.grad.data.norm(2).item() ** 2
            for p in model.parameters()
            if p.grad is not None
        ) ** 0.5
        
        # Initialize EMA on first call
        if self.ema_grad_norm is None:
            self.ema_grad_norm = total_norm
            return torch.tensor(1.0, device=device, dtype=dtype)
        
        # Update EMA with current gradient norm
        self.ema_grad_norm = 0.9 * self.ema_grad_norm + 0.1 * total_norm
        
        # Stability = inverse of difference from EMA (smooth = high stability)
        R_t = 1.0 / (abs(total_norm - self.ema_grad_norm) + self.epsilon)
        
        # Clamp to prevent extreme values
        return torch.clamp(
            torch.tensor(R_t, device=device, dtype=dtype),
            min=0.1,
            max=10.0
        )
    
    def compute_D_t(self, activations: torch.Tensor) -> torch.Tensor:
        """
        Compute D(t): Activation Entropy via KL divergence.
        
        D(t) measures how much batch activations deviate from the global mean.
        High D_t = diverse activations; Low D_t = collapsed/correlated activations.
        
        Args:
            activations (torch.Tensor): Shape (batch_size, hidden_dim)
            
        Returns:
            torch.Tensor: Entropy metric, clamped to [1e-6, 10.0]
        """
        # Numerically stable path: log_softmax avoids log(0) issues in low precision.
        log_p = F.log_softmax(activations, dim=-1)
        p = torch.exp(log_p)
        
        # Compute global mean activation
        p_global = torch.mean(p, dim=0, keepdim=True)
        
        # KL divergence: D(p || p_global)
        # This measures deviation of batch distribution from global mean
        kl_div = F.kl_div(
            log_p,
            p_global.expand_as(p),
            reduction='batchmean'
        )
        
        # Clamp to stable range
        return torch.clamp(kl_div, min=1e-6, max=10.0)
    
    def forward(
        self,
        activations: torch.Tensor,
        model: nn.Module,
        step_t: int
    ) -> Tuple[float, float, float, float, torch.Tensor]:
        """
        Compute harmonic coherence field with logarithmic stabilization.
        
        The forward pass applies logarithmic scaling to prevent gradient explosions
        when entropy becomes very small. Harmonic modulation creates quasi-periodic
        learning schedules across multiple frequency scales.
        
        Args:
            activations (torch.Tensor): Hidden layer activations (batch_size, hidden_dim)
            model (nn.Module): Neural network for gradient extraction
            step_t (int): Current training step / epoch number
            
        Returns:
            Tuple containing:
                - ema_theta (float): EMA-smoothed coherence field value
                - C_t (float): Representation similarity score
                - R_t (float): Gradient stability score  
                - D_t (float): Activation entropy score
                - base_theta_tensor (torch.Tensor): Raw theta value (for loss graphs)
        """
        # Compute three internal coherence metrics
        C_t = self.compute_C_t(activations)
        R_t = self.compute_R_t(model, activations.device, activations.dtype)
        D_t = self.compute_D_t(activations)
        
        # LOGARITHMIC STABILIZATION (prevents gradient explosions)
        # Using log(x + 1) ensures bounded growth even when D_t becomes very small
        # This implements the critical fix: linear growth in log-space = exponential suppression
        base_theta_tensor = torch.log(
            ((C_t * R_t) / (D_t + 1e-6)) + 1.0
        )
        base_theta_val = base_theta_tensor.item()
        
        # QUASI-PERIODIC HARMONIC MODULATION
        # Combine multiple frequencies for multi-scale exploration
        harmonic_sum = sum(
            math.sin(step_t * n * self.phi * math.pi)
            for n in self.harmonics
        )
        
        # Scale harmonic contribution by base theta
        harmonic_multiplier = base_theta_val * (harmonic_sum / len(self.harmonics))
        
        # Final theta = harmonic modulation + additive baseline (psi_base)
        theta_full = harmonic_multiplier + self.psi_base
        
        # Apply EMA for smooth theta evolution
        if self.ema_theta is None:
            self.ema_theta = theta_full
        else:
            # alpha=0.1 means 90% old state, 10% new observation
            self.ema_theta = 0.9 * self.ema_theta + 0.1 * theta_full
        
        return (
            self.ema_theta,
            C_t.item(),
            R_t.item(),
            D_t.item(),
            base_theta_tensor
        )
    
    def reset_state(self):
        """Reset internal EMA buffers (call between different training runs)."""
        self.ema_grad_norm = None
        self.ema_theta = None
