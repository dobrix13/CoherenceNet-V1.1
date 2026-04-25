"""
Harmonic Optimizer: Dynamic learning rate modulation based on coherence metrics.

This wrapper modulates the base learning rate according to the coherence field (theta),
enabling the network to self-adjust its learning rate based on internal structure quality.
"""

import torch.optim as optim
from typing import Optional


class HarmonicOptimizer:
    """
    Wraps a PyTorch optimizer to dynamically modulate learning rates based on coherence.
    
    The learning rate is scaled by coherence_ratio = theta / psi_base, allowing the
    optimizer to slow down when coherence is poor and speed up when coherence is high.
    
    Args:
        optimizer (torch.optim.Optimizer): Base PyTorch optimizer (Adam, SGD, etc.)
        base_lr (float): Base learning rate. Default: 0.005
    """
    
    def __init__(self, optimizer: optim.Optimizer, base_lr: float = 0.005):
        """Initialize the harmonic optimizer wrapper."""
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.current_lr = base_lr
    
    def step_with_coherence(self, theta_full: float, psi_base: float = 42.0) -> None:
        """
        Perform optimization step with coherence-modulated learning rate.
        
        The learning rate is dynamically adjusted based on the coherence field:
        - If theta > psi_base: network is coherent, increase learning rate
        - If theta < psi_base: network loses coherence, decrease learning rate
        - If theta ≈ psi_base: maintain base learning rate
        
        Args:
            theta_full (float): Current harmonic coherence field value
            psi_base (float): High-inertia baseline (should match CDM parameter)
        """
        # Compute coherence ratio (theta relative to baseline)
        coherence_ratio = theta_full / psi_base
        
        # Scale base learning rate by coherence
        # dynamic_lr = base_lr * (theta / psi_base)
        # Clamped to reasonable bounds [1e-6, 1e-2]
        dynamic_lr = max(1e-6, min(1e-2, self.base_lr * coherence_ratio))
        self.current_lr = dynamic_lr
        
        # Update all parameter groups with new learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = dynamic_lr
        
        # Execute optimizer step with modulated learning rate
        self.optimizer.step()
    
    def get_current_lr(self) -> float:
        """Return the current learning rate."""
        return self.current_lr
    
    def get_base_lr(self) -> float:
        """Return the base learning rate."""
        return self.base_lr
