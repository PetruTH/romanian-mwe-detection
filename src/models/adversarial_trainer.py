"""
Adversarial training utilities.

Provides lambda annealing schedule for the gradient reversal layer,
following the DANN algorithm (Ganin et al., 2016).

The lambda parameter controls the strength of adversarial gradient reversal.
During early training, lambda is small (weak adversarial signal) to let the
feature extractor learn useful representations. It gradually increases to
enforce language-independent features.

Schedule from Ganin et al. (2016):
    λ(p) = (2 / (1 + exp(-γ * p))) - 1

where p ∈ [0, 1] is the training progress and γ controls the schedule speed.
"""

import math


class LambdaScheduler:
    """
    Lambda annealing scheduler for gradient reversal.

    Smoothly increases lambda from 0 to max_lambda during training
    using a sigmoid-based schedule.

    Args:
        gamma: Controls the speed of lambda change. Higher = faster increase.
               Default: 10.0 (from Ganin et al., 2016).
        max_lambda: Maximum lambda value at the end of training.
    """

    def __init__(self, gamma: float = 10.0, max_lambda: float = 1.0):
        self.gamma = gamma
        self.max_lambda = max_lambda

    def get_lambda(self, progress: float) -> float:
        """
        Compute lambda value based on training progress.

        Args:
            progress: Training progress from 0.0 (start) to 1.0 (end).

        Returns:
            Lambda value for gradient reversal.
        """
        progress = max(0.0, min(1.0, progress))
        lambda_ = 2.0 / (1.0 + math.exp(-self.gamma * progress)) - 1.0
        return self.max_lambda * lambda_
