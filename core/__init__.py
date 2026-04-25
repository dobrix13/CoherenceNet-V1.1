"""
CoherenceNet Core Module: 
Coherence Dynamics, Harmonic Optimization, and Theta-Aware Layers.
"""

from .cdm import CoherenceDynamicsModule
from .harmonic_optimizer import HarmonicOptimizer
from .theta_layers import (
    ThetaAwareConv2d,
    ThetaAwareEmbedding,
    ThetaAwareAttention,
    ThetaAwareLayerNorm,
    ThetaAwareDropout,
    ThetaAwareNetwork,
    ThetaAwareVisionNet,
)

__all__ = [
    "CoherenceDynamicsModule",
    "HarmonicOptimizer",
    "ThetaAwareConv2d",
    "ThetaAwareEmbedding",
    "ThetaAwareAttention",
    "ThetaAwareLayerNorm",
    "ThetaAwareDropout",
    "ThetaAwareNetwork",
    "ThetaAwareVisionNet",
]
