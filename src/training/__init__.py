"""
Training module for Romanian MWE detection.
"""

from src.training.train import train_model
from src.training.evaluate import evaluate
from src.training.adversarial_loss import MWEAdversarialLoss

__all__ = ["train_model", "evaluate", "MWEAdversarialLoss"]
