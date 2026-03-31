"""
MWE Classifier: Full model combining pretrained transformer encoder with optional
lateral inhibition layer and adversarial language discriminator.

Architecture (from Figure 1 of the paper):

    Input tokens → BERT/XLM-R (Feature Extractor F) → embeddings
                                                         │
                                              ┌──────────┴──────────┐
                                              ▼                      ▼
                                   [Lateral Inhibition]      Gradient Reversal
                                              │                      │
                                              ▼                      ▼
                                     Classifier C              Language Disc. LG
                                     (MWE labels)              (language labels)

Monolingual training: Only uses Feature Extractor F + Classifier C
Multilingual training: Adds Lateral Inhibition and/or Adversarial Language Discriminator

Models used in the paper:
    Monolingual:
    - RoBERT (readerbench/RoBERT-base) — Romanian BERT
    - Distil-RoBERT — Distilled Romanian BERT
    - M-BERT (bert-base-multilingual-cased) — Multilingual BERT
    - XLM-RoBERTa (xlm-roberta-base) — Cross-lingual RoBERTa

    Multilingual:
    - M-BERT with/without LI and/or Adversarial Training
    - XLM-RoBERTa with/without LI and/or Adversarial Training
"""

import os
# Workaround for timm/transformers version conflict in some environments
os.environ.setdefault("TRANSFORMERS_NO_TIMM", "1")

import torch
import torch.nn as nn
from transformers import AutoConfig

from src.models.lateral_inhibition import LateralInhibitionLayer
from src.models.gradient_reversal import GradientReversalLayer


def _load_pretrained_encoder(model_name: str):
    """
    Load pretrained transformer encoder using specific model classes
    to avoid AutoModel's lazy import of all model types (which can
    trigger timm import errors in some environments).
    """
    config = AutoConfig.from_pretrained(model_name)
    model_type = config.model_type

    if model_type == "xlm-roberta":
        from transformers import XLMRobertaModel
        return XLMRobertaModel.from_pretrained(model_name), config
    elif model_type == "bert":
        from transformers import BertModel
        return BertModel.from_pretrained(model_name), config
    elif model_type == "roberta":
        from transformers import RobertaModel
        return RobertaModel.from_pretrained(model_name), config
    elif model_type == "distilbert":
        from transformers import DistilBertModel
        return DistilBertModel.from_pretrained(model_name), config
    else:
        # Fallback to AutoModel for other types
        from transformers import AutoModel
        return AutoModel.from_pretrained(model_name), config


class MWEClassifier(nn.Module):
    """
    Full MWE classification model.

    Combines:
    1. Pretrained transformer as feature extractor
    2. Optional lateral inhibition layer for sparse, context-dependent features
    3. Linear classifier for BIO sequence tagging
    4. Optional adversarial language discriminator with gradient reversal

    Args:
        model_name: HuggingFace model name/path for the pretrained transformer.
        num_labels: Number of BIO labels for MWE classification.
        num_languages: Number of languages for adversarial training.
        use_lateral_inhibition: Whether to apply lateral inhibition layer.
        use_adversarial: Whether to use adversarial language discrimination.
        dropout_rate: Dropout probability applied to encoder outputs.
        lambda_adv: Initial lambda for gradient reversal scaling.
        surrogate_beta: Beta parameter for lateral inhibition surrogate gradient.
        label_smoothing: Label smoothing epsilon for cross-entropy loss (0.0 = none).
    """

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        num_languages: int = 14,
        use_lateral_inhibition: bool = False,
        use_adversarial: bool = False,
        dropout_rate: float = 0.1,
        lambda_adv: float = 1.0,
        label_smoothing: float = 0.0,
        surrogate_beta: float = 10.0,
    ):
        super().__init__()

        self.num_labels = num_labels
        self.num_languages = num_languages
        self.use_lateral_inhibition = use_lateral_inhibition
        self.use_adversarial = use_adversarial
        self.label_smoothing = label_smoothing

        # ---- Feature Extractor F ----
        self.encoder, self.config = _load_pretrained_encoder(model_name)
        hidden_size = self.config.hidden_size

        # Dropout applied to encoder outputs
        self.dropout = nn.Dropout(dropout_rate)

        # ---- Lateral Inhibition Layer (optional) ----
        if use_lateral_inhibition:
            self.lateral_inhibition = LateralInhibitionLayer(
                hidden_size=hidden_size,
                beta=surrogate_beta,
            )

        # ---- Classifier C (MWE label prediction) ----
        # Standard sequence tagging: linear layer on top of token embeddings
        self.classifier = nn.Linear(hidden_size, num_labels)

        # ---- Language Discriminator LG (optional, for adversarial training) ----
        if use_adversarial:
            self.gradient_reversal = GradientReversalLayer(lambda_=lambda_adv)
            # 2-layer MLP for language classification
            self.language_discriminator = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_size, num_languages),
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None,
        language_ids: torch.Tensor = None,
    ) -> dict:
        """
        Forward pass through the full model.

        Args:
            input_ids: Token IDs, shape (batch_size, seq_len).
            attention_mask: Attention mask, shape (batch_size, seq_len).
            labels: MWE BIO labels, shape (batch_size, seq_len). Optional.
            language_ids: Language IDs, shape (batch_size,). For adversarial training.

        Returns:
            Dictionary containing:
            - 'logits': MWE classification logits (batch, seq_len, num_labels)
            - 'loss': MWE classification loss (if labels provided)
            - 'language_logits': Language prediction logits (if adversarial)
            - 'language_loss': Language classification loss (if adversarial + language_ids)
        """
        # ---- Feature Extraction ----
        encoder_outputs = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        )
        # Use last hidden state as token-level features
        sequence_output = encoder_outputs.last_hidden_state  # (batch, seq_len, hidden)
        sequence_output = self.dropout(sequence_output)

        # ---- Lateral Inhibition (applied before classifier) ----
        if self.use_lateral_inhibition:
            classifier_input = self.lateral_inhibition(sequence_output)
        else:
            classifier_input = sequence_output

        # ---- MWE Classification ----
        logits = self.classifier(classifier_input)  # (batch, seq_len, num_labels)

        result = {"logits": logits}

        # Compute MWE classification loss
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(
                ignore_index=-100,
                label_smoothing=self.label_smoothing,
            )
            loss = loss_fct(
                logits.view(-1, self.num_labels), labels.view(-1)
            )
            result["loss"] = loss

        # ---- Adversarial Language Discrimination ----
        if self.use_adversarial and language_ids is not None:
            # Mean pooling over non-padded tokens for sentence-level representation
            mask_expanded = attention_mask.unsqueeze(-1).float()  # (batch, seq_len, 1)
            sum_embeddings = (sequence_output * mask_expanded).sum(dim=1)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
            pooled_output = sum_embeddings / sum_mask  # (batch, hidden)

            # Apply gradient reversal before language discriminator
            reversed_output = self.gradient_reversal(pooled_output)

            # Language prediction
            language_logits = self.language_discriminator(reversed_output)
            result["language_logits"] = language_logits

            # Language classification loss
            lang_loss_fct = nn.CrossEntropyLoss()
            language_loss = lang_loss_fct(language_logits, language_ids)
            result["language_loss"] = language_loss

        return result

    def set_adversarial_lambda(self, lambda_: float):
        """Update the gradient reversal scaling factor during training."""
        if self.use_adversarial:
            self.gradient_reversal.set_lambda(lambda_)

    def get_num_parameters(self) -> dict:
        """Return parameter counts for each component."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        encoder = sum(p.numel() for p in self.encoder.parameters())

        info = {
            "total": total,
            "trainable": trainable,
            "encoder": encoder,
            "classifier": sum(p.numel() for p in self.classifier.parameters()),
        }

        if self.use_lateral_inhibition:
            info["lateral_inhibition"] = sum(
                p.numel() for p in self.lateral_inhibition.parameters()
            )

        if self.use_adversarial:
            info["language_discriminator"] = sum(
                p.numel() for p in self.language_discriminator.parameters()
            )

        return info
