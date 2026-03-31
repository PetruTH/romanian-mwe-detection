"""
Gradient Reversal Layer (GRL) for Domain-Adversarial Neural Networks.

Implements the gradient reversal mechanism from:
  Ganin et al. (2016) "Domain-Adversarial Training of Neural Networks"

Applied to multilingual adversarial training in:
  Avram et al. (2023) "Romanian Multiword Expression Detection Using Multilingual
  Adversarial Training and Lateral Inhibition"

The GRL is placed between the feature extractor (BERT) and the language
discriminator. During the forward pass, it acts as an identity function.
During the backward pass, it reverses (negates) the gradient, scaled by lambda.

This forces the feature extractor to produce language-independent embeddings:
the language discriminator tries to identify the language, while the feature
extractor (via reversed gradients) tries to fool it.

From the paper (Equation 2):
    θ_F = θ_F - α * (∂L_y/∂θ_F - λ * ∂L_lg/∂θ_F)

The subtraction of λ * ∂L_lg/∂θ_F is achieved by the GRL negating the gradient.
"""

import torch
import torch.nn as nn
from torch.autograd import Function


class GradientReversalFunction(Function):
    """
    Gradient reversal autograd function.

    Forward: identity (passes input unchanged)
    Backward: negates gradient, scaled by lambda

    This is the core mechanism that enables adversarial training by making
    the feature extractor's gradients work against the language discriminator.
    """

    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    Gradient Reversal Layer module.

    Wraps GradientReversalFunction as an nn.Module for easy integration
    into PyTorch model architectures.

    Args:
        lambda_: Scaling factor for gradient reversal.
                 Higher values = stronger adversarial signal.
                 Can be updated during training (e.g., annealed).
    """

    def __init__(self, lambda_: float = 1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.lambda_)

    def set_lambda(self, lambda_: float):
        """Update the lambda scaling factor during training."""
        self.lambda_ = lambda_

    def extra_repr(self) -> str:
        return f"lambda_={self.lambda_}"
