"""
Theta-Aware Layers: Normalization and regularization that adapt to coherence metrics.

These layers modulate their behavior based on the coherence field (theta), enabling
architecture-level feedback from the coherence dynamics module.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ThetaAwareConv2d(nn.Conv2d):
    """
    Convolution with theta-dependent filter scaling.

    When theta falls below psi_base, the effective filter response contracts,
    which makes updates more conservative under incoherent states. When theta
    rises above psi_base, filters are allowed to expand modestly.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        alpha: float = 0.2,
        min_scale: float = 0.75,
        max_scale: float = 1.25,
        psi_base: float = 42.0,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
        )
        self.alpha = alpha
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.psi_base = psi_base
        self.theta_smoothed = None

    def set_theta(self, theta: float) -> None:
        """Update the current theta value from CDM."""
        self.theta_smoothed = theta

    def _filter_scale(self) -> float:
        if self.theta_smoothed is None:
            return 1.0
        coherence_factor = self.theta_smoothed / self.psi_base
        scale = 1.0 + self.alpha * (coherence_factor - 1.0)
        return max(self.min_scale, min(self.max_scale, scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self._filter_scale()
        weight = self.weight * scale
        bias = self.bias
        if self.padding_mode != "zeros":
            x = F.pad(x, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            padding = (0, 0)
        else:
            padding = self.padding
        return F.conv2d(x, weight, bias, self.stride, padding, self.dilation, self.groups)


class ThetaAwareLayerNorm(nn.Module):
    """
    Layer normalization with theta-dependent adaptive scaling.
    
    Scales normalized activations by a factor that depends on the coherence field:
    scale = 1 + alpha * ((theta_smoothed / psi_base) - 1.0)
    
    When theta is high (coherent): scale amplifies normalized features
    When theta is low (incoherent): scale dampens features
    
    Args:
        normalized_shape (int or tuple): Shape of input to be normalized
        eps (float): Small constant for numerical stability
        alpha (float): Coupling strength between theta and layer output
        psi_base (float): Baseline theta value for normalization
    """
    
    def __init__(
        self,
        normalized_shape: int,
        eps: float = 1e-5,
        alpha: float = 0.1,
        psi_base: float = 42.0
    ):
        super().__init__()
        
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.alpha = alpha
        self.psi_base = psi_base
        
        # Learnable affine parameters
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        
        # State tracking
        self.theta_smoothed = None
    
    def set_theta(self, theta: float) -> None:
        """Update the current theta value from CDM."""
        self.theta_smoothed = theta
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply layer norm with theta-dependent adaptive scaling.
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            torch.Tensor: Normalized and scaled output
        """
        # Standard layer normalization
        normalized = F.layer_norm(x, (self.normalized_shape,), eps=self.eps)
        
        # Apply learnable affine transform
        output = normalized * self.weight + self.bias
        
        # Apply theta-dependent scaling if theta is available
        if self.theta_smoothed is not None:
            coherence_factor = self.theta_smoothed / self.psi_base
            scale = 1.0 + self.alpha * (coherence_factor - 1.0)
            output = output * scale
        
        return output


class ThetaAwareDropout(nn.Module):
    """
    Dropout with theta-dependent dynamic dropout probability.
    
    The dropout rate adapts based on coherence:
    p_active = clamp(base_p / ((theta_smoothed / psi_base) + eps), 0.01, 0.5)
    
    When theta is high (coherent): lower dropout (preserve more features)
    When theta is low (incoherent): higher dropout (regularize more)
    
    Args:
        base_p (float): Base dropout probability
        psi_base (float): Baseline theta value for normalization
    """
    
    def __init__(
        self,
        base_p: float = 0.2,
        psi_base: float = 42.0
    ):
        super().__init__()
        
        self.base_p = base_p
        self.psi_base = psi_base
        self.eps = 1e-6
        
        # State tracking
        self.theta_smoothed = None
    
    def set_theta(self, theta: float) -> None:
        """Update the current theta value from CDM."""
        self.theta_smoothed = theta
    
    def forward(self, x: torch.Tensor, training: Optional[bool] = None) -> torch.Tensor:
        """
        Apply dropout with theta-dependent probability.
        
        Args:
            x (torch.Tensor): Input tensor
            training (bool): Whether in training mode (ignored if theta_smoothed is None)
            
        Returns:
            torch.Tensor: Dropout-applied output
        """
        # During inference, no dropout
        if not self.training and training is None:
            return x
        
        # Compute dynamic dropout probability
        if self.theta_smoothed is not None:
            coherence_factor = self.theta_smoothed / self.psi_base
            # Inverse relationship: high coherence = low dropout
            p_active = max(0.01, min(0.5, self.base_p / (coherence_factor + self.eps)))
        else:
            p_active = self.base_p
        
        return F.dropout(x, p=p_active, training=self.training or training)


class ThetaAwareNetwork(nn.Module):
    """
    Simple neural network with theta-aware layers integrated.
    
    Example usage in experiments.
    """
    
    def __init__(
        self,
        input_dim: int = 20,
        hidden_dim: int = 64,
        output_dim: int = 2,
        psi_base: float = 42.0
    ):
        super().__init__()
        
        self.psi_base = psi_base
        
        # Standard layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        
        # Theta-aware layers
        self.norm1 = ThetaAwareLayerNorm(hidden_dim, psi_base=psi_base)
        self.dropout1 = ThetaAwareDropout(base_p=0.2, psi_base=psi_base)
        
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = ThetaAwareLayerNorm(hidden_dim, psi_base=psi_base)
        self.dropout2 = ThetaAwareDropout(base_p=0.2, psi_base=psi_base)
        
        self.fc3 = nn.Linear(hidden_dim, output_dim)
    
    def set_theta(self, theta: float) -> None:
        """Propagate theta value to all theta-aware layers."""
        self.norm1.set_theta(theta)
        self.dropout1.set_theta(theta)
        self.norm2.set_theta(theta)
        self.dropout2.set_theta(theta)
    
    def forward(self, x: torch.Tensor, return_activations: bool = False):
        """
        Forward pass with optional activation output.
        
        Args:
            x (torch.Tensor): Input features
            return_activations (bool): If True, return hidden layer activations
            
        Returns:
            logits or (logits, activations) tuple
        """
        # First layer
        x = F.relu(self.fc1(x))
        x = self.norm1(x)
        x = self.dropout1(x)
        
        # Second layer (save activations here if requested)
        x = F.relu(self.fc2(x))
        activations = x.clone().detach()
        x = self.norm2(x)
        x = self.dropout2(x)
        
        # Output layer
        logits = self.fc3(x)
        
        if return_activations:
            return logits, activations
        return logits


class ThetaAwareEmbedding(nn.Module):
    """
    Embedding layer whose output scale is gated by coherence.

    When theta is high (coherent state): embeddings are amplified slightly,
    allowing strongly resonant tokens to contribute more to the representation.
    When theta is low (fragmented state): embeddings are dampened, reducing
    the influence of incoherent token patterns.
    """

    def __init__(self, vocab_size: int, embed_dim: int, alpha: float = 0.15, psi_base: float = 42.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.alpha = alpha
        self.psi_base = psi_base
        self.theta_smoothed = None

    def set_theta(self, theta: float) -> None:
        self.theta_smoothed = theta

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.embedding(token_ids)  # (batch, seq, dim)
        if self.theta_smoothed is not None:
            coherence_factor = self.theta_smoothed / self.psi_base
            scale = 1.0 + self.alpha * (coherence_factor - 1.0)
            scale = max(0.5, min(1.5, scale))
            embeds = embeds * scale
        return embeds


class ThetaAwareAttention(nn.Module):
    """
    Single-head dot-product attention where the temperature is modulated by theta.

    High theta (coherent): lower temperature -> sharper attention focus.
    Low theta (fragmented): higher temperature -> diffuse, noisy attention.

    This means when the network reads incoherent text the attention
    cannot crystallise around any specific token — entropy wins.
    """

    def __init__(self, embed_dim: int, psi_base: float = 42.0, base_temp: float = 1.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.psi_base = psi_base
        self.base_temp = base_temp
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.theta_smoothed = None

    def set_theta(self, theta: float) -> None:
        self.theta_smoothed = theta

    def _temperature(self) -> float:
        if self.theta_smoothed is None:
            return self.base_temp
        coherence_factor = self.theta_smoothed / self.psi_base
        # High coherence -> lower temp (sharper focus)
        temp = self.base_temp / max(0.5, coherence_factor)
        return max(0.3, min(3.0, temp))

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, embed_dim)
            key_padding_mask: (batch, seq_len) bool, True = ignore
        Returns:
            attended: (batch, seq_len, embed_dim)
        """
        B, S, D = x.shape
        scale = (D ** -0.5) / self._temperature()

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        scores = torch.bmm(Q, K.transpose(1, 2)) * scale  # (B, S, S)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.bmm(attn, V)
        return self.out_proj(out)


class HexaMirrorEngine(nn.Module):
    """
    Latent-space 1+6 topology with a central anchor and six mirror projections.

    The module returns a synthesised representation and a scalar mirror stress
    metric that measures how far the mirror projections drift from the center.
    """

    def __init__(self, in_features: int, proj_dim: int = 27):
        super().__init__()
        self.in_features = in_features
        self.proj_dim = proj_dim
        self.pyramid_core = nn.Linear(in_features, proj_dim)
        self.mirrors = nn.ModuleList(
            [nn.Linear(in_features, proj_dim) for _ in range(6)]
        )

    def calculate_mirror_stress(
        self,
        center: torch.Tensor,
        reflections: list[torch.Tensor],
    ) -> torch.Tensor:
        """Return batch-mean mirror stress, where 0 = aligned and 2 = opposite."""
        center_norm = F.normalize(center, p=2, dim=1)
        stresses = []
        for reflection in reflections:
            reflection_norm = F.normalize(reflection, p=2, dim=1)
            cos_sim = F.cosine_similarity(center_norm, reflection_norm, dim=1)
            stresses.append(1.0 - cos_sim)

        stress_tensor = torch.stack(stresses, dim=0)
        return stress_tensor.mean()

    def forward(
        self,
        x: torch.Tensor,
        apply_hard_gate: bool = False,
        soft_attenuation: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() > 2:
            x = x.flatten(1)

        center_truth = self.pyramid_core(x)

        if apply_hard_gate:
            dist = center_truth.new_tensor(0.0)
            return center_truth, dist

        reflections = [mirror(x) for mirror in self.mirrors]
        dist = self.calculate_mirror_stress(center_truth, reflections)
        reflections_mean = torch.stack(reflections, dim=0).mean(dim=0)
        output = center_truth + (soft_attenuation * reflections_mean)
        return output, dist


class ThetaAwareVisionNet(nn.Module):
    """
    Compact vision network with theta-aware convolutions.

    The default channel plan follows 27-based scaling: 27 -> 54 -> 108.
    """

    def __init__(
        self,
        input_channels: int = 3,
        channels: tuple[int, int, int] = (27, 54, 108),
        num_classes: int = 10,
        psi_base: float = 27.0,
    ):
        super().__init__()

        c1, c2, c3 = channels
        self.conv1 = ThetaAwareConv2d(input_channels, c1, kernel_size=3, padding=1, psi_base=psi_base)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = ThetaAwareConv2d(c1, c2, kernel_size=3, padding=1, psi_base=psi_base)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = ThetaAwareConv2d(c2, c3, kernel_size=3, padding=1, psi_base=psi_base)
        self.bn3 = nn.BatchNorm2d(c3)

        self.dropout = ThetaAwareDropout(base_p=0.2, psi_base=psi_base)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3, c2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(c2, num_classes),
        )

    def set_theta(self, theta: float) -> None:
        """Propagate theta to theta-aware layers."""
        self.conv1.set_theta(theta)
        self.conv2.set_theta(theta)
        self.conv3.set_theta(theta)
        self.dropout.set_theta(theta)

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.adaptive_avg_pool2d(x, (1, 1))

        activations = x.flatten(1)
        x = self.dropout(activations)
        logits = self.head(x)

        if return_activations:
            return logits, activations
        return logits
