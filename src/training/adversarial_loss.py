"""
Loss computation for MWE detection with adversarial training.

Combines the MWE sequence tagging loss with the adversarial language
discrimination loss.

From the paper (Section 3.4, Equation 2):
    θ_F = θ_F - α * (∂L_y/∂θ_F - λ * ∂L_lg/∂θ_F)

Note: The gradient reversal is handled by the GRL in the model, so
the language loss is simply added here (not subtracted). The GRL
takes care of negating the gradient flowing to the feature extractor.
"""

import torch
import torch.nn as nn


class MWEAdversarialLoss(nn.Module):
    """
    Combined loss for MWE detection with adversarial language discrimination.

    Total loss = L_mwe + λ * L_language

    where L_mwe is the cross-entropy loss for MWE BIO tag prediction
    and L_language is the cross-entropy loss for language identification.

    Args:
        lambda_adv: Weight for the adversarial language loss component.
    """

    def __init__(self, lambda_adv: float = 1.0):
        super().__init__()
        self.lambda_adv = lambda_adv
        self.mwe_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        self.lang_loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        mwe_logits: torch.Tensor,
        mwe_labels: torch.Tensor,
        lang_logits: torch.Tensor = None,
        lang_labels: torch.Tensor = None,
    ) -> dict:
        """
        Compute combined loss.

        Args:
            mwe_logits: MWE classification logits (batch*seq_len, num_labels).
            mwe_labels: MWE ground truth labels (batch*seq_len,).
            lang_logits: Language classification logits (batch, num_languages).
            lang_labels: Language ground truth labels (batch,).

        Returns:
            Dictionary with:
            - 'total_loss': Combined loss for backpropagation
            - 'mwe_loss': MWE classification loss
            - 'lang_loss': Language classification loss (if applicable)
        """
        mwe_loss = self.mwe_loss_fn(mwe_logits, mwe_labels)

        result = {
            "total_loss": mwe_loss,
            "mwe_loss": mwe_loss,
        }

        if lang_logits is not None and lang_labels is not None:
            lang_loss = self.lang_loss_fn(lang_logits, lang_labels)
            result["lang_loss"] = lang_loss
            result["total_loss"] = mwe_loss + self.lambda_adv * lang_loss

        return result
