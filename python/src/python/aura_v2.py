"""
AURA-v2 (Adaptive Unit-variance Rational-Asinh) Activation Function
===================================================================
A self-normalizing, outlier-tamed, smooth non-monotonic activation function
designed to address 5 core bottlenecks of existing activations (ReLU, GELU,
SiLU/Swish, Mish, SELU, Tanh, SwiGLU):
  1. Mean/Variance Drift & Deep Signal Collapse (calibrated to E[f(x)]=0, Var[f(x)]=1)
  2. Dead Neurons & Exponential Left-Tail Vanishing (polynomial tail gradient floor)
  3. Massive Activations / Heavy-Tail Outliers breaking INT8/INT4 Quantization (asinh soft ceiling)
  4. Spectral Bias on High-Frequency Signals (hybrid SiLU gating + Tanh odd curvature)
  5. Architecture Rigidity (optional 2-scalar per-layer adaptive variant: AURAv2Adaptive)

Formula:
    core(x) = x * sigmoid(beta * x) + c * tanh(x) + alpha * x
    AURA_v2(x) = gamma * (tau * asinh(core(x) / tau) - mu)

Default self-normalizing constants (for x ~ N(0, 1)):
    tau   = 3.0
    beta  = 1.35
    c     = 0.45
    alpha = 0.08
    mu    = 0.2298501
    gamma = 1.1704792
"""

import numpy as np

AURA_TAU = 3.0
AURA_BETA = 1.35
AURA_C = 0.45
AURA_ALPHA = 0.08
AURA_MU = 0.2298501
AURA_GAMMA = 1.1704792


def aura_v2_numpy(x: np.ndarray) -> np.ndarray:
    """Fast vectorized NumPy implementation of AURA-v2."""
    x_c = np.clip(AURA_BETA * x, -500.0, 500.0)
    s = 1.0 / (1.0 + np.exp(-x_c))
    core = x * s + AURA_C * np.tanh(x) + AURA_ALPHA * x
    return AURA_GAMMA * (AURA_TAU * np.arcsinh(core / AURA_TAU) - AURA_MU)


def d_aura_v2_numpy(x: np.ndarray) -> np.ndarray:
    """Exact analytical derivative of AURA-v2 in NumPy."""
    x_c = np.clip(AURA_BETA * x, -500.0, 500.0)
    s = 1.0 / (1.0 + np.exp(-x_c))
    th = np.tanh(x)
    core = x * s + AURA_C * th + AURA_ALPHA * x
    dcore = s + AURA_BETA * x * s * (1.0 - s) + AURA_C * (1.0 - th * th) + AURA_ALPHA
    return AURA_GAMMA * dcore / np.sqrt(1.0 + (core / AURA_TAU) ** 2)


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class AURAv2(nn.Module):
        """Drop-in zero-parameter PyTorch replacement for nn.GELU / nn.SiLU / nn.ReLU."""
        def __init__(self, tau: float = AURA_TAU, beta: float = AURA_BETA,
                     c: float = AURA_C, alpha: float = AURA_ALPHA,
                     mu: float = AURA_MU, gamma: float = AURA_GAMMA):
            super().__init__()
            self.tau = tau
            self.beta = beta
            self.c = c
            self.alpha = alpha
            self.mu = mu
            self.gamma = gamma

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            core = x * torch.sigmoid(self.beta * x) + self.c * torch.tanh(x) + self.alpha * x
            return self.gamma * (self.tau * torch.asinh(core / self.tau) - self.mu)

    class AURAv2Adaptive(nn.Module):
        """
        Adaptive per-layer/per-channel PyTorch variant (adds only 2 learnable scalars per layer).
        Allows early layers to emphasize odd spectral curvature (c) and deeper layers
        to emphasize selective gating (beta).
        """
        def __init__(self, num_channels: int = 1, tau: float = AURA_TAU, alpha: float = AURA_ALPHA):
            super().__init__()
            self.tau = tau
            self.alpha = alpha
            self.beta = nn.Parameter(torch.full((num_channels,), AURA_BETA))
            self.c = nn.Parameter(torch.full((num_channels,), AURA_C))
            self.mu = AURA_MU
            self.gamma = AURA_GAMMA

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            beta = self.beta.clamp(0.2, 5.0)
            c = self.c.clamp(-1.0, 2.5)
            core = x * torch.sigmoid(beta * x) + c * torch.tanh(x) + self.alpha * x
            return self.gamma * (self.tau * torch.asinh(core / self.tau) - self.mu)

except ImportError:
    pass
