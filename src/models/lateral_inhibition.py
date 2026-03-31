"""
Lateral Inhibition Layer for sequence tagging.

Implements the neural lateral inhibition mechanism from:
  Pais (2022) "RACAI at SemEval-2022 Task 11: Complex named entity recognition
  using a lateral inhibition mechanism"

Applied to MWE detection in:
  Avram et al. (2023) "Romanian Multiword Expression Detection Using Multilingual
  Adversarial Training and Lateral Inhibition"

The lateral inhibition layer creates a binary gate for each embedding dimension
based on cross-dimensional interactions, inspired by biological lateral inhibition
in the brain where neurons inhibit their neighbors.

Equation (from the paper):
    Y = X * Diag(H(X * ZeroDiag(W^T) + b))

Where:
    X: input embeddings (batch_size, seq_len, hidden_size)
    W: weight matrix (hidden_size, hidden_size)
    ZeroDiag(W^T): transpose of W with diagonal set to zero (no self-connections)
    H: Heaviside step function (1 if x > 0, else 0)
    Diag: creates diagonal matrix (effectively element-wise multiplication)
    b: bias vector (hidden_size)

The key insight is that ZeroDiag removes self-connections, so each dimension's
gate depends only on OTHER dimensions — mimicking biological lateral inhibition.

Since the Heaviside function is not differentiable, the backward pass uses
surrogate gradient learning (Neftci et al., 2019) with the parameterized
Sigmoid function (Wunderlich and Pehle, 2021):
    grad H(x) ≈ grad sigmoid(beta * x) = beta * sigmoid(beta*x) * (1 - sigmoid(beta*x))
"""

import torch
import torch.nn as nn


class SurrogateHeaviside(torch.autograd.Function):
    """
    Heaviside step function with surrogate gradient.

    Forward pass:
        H(x) = 1 if x > 0, else 0

    Backward pass (surrogate gradient):
        Uses derivative of sigmoid(beta * x) as approximation:
        d/dx sigmoid(beta*x) = beta * sigmoid(beta*x) * (1 - sigmoid(beta*x))

    This technique is known as surrogate gradient learning, commonly used in
    spiking neural networks (Neftci et al., 2019).
    """

    @staticmethod
    def forward(ctx, x, beta):
        ctx.save_for_backward(x)
        ctx.beta = beta
        return (x > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        beta = ctx.beta
        # Surrogate gradient: derivative of sigmoid(beta * x)
        sigmoid_x = torch.sigmoid(beta * x)
        surrogate_grad = beta * sigmoid_x * (1.0 - sigmoid_x)
        return grad_output * surrogate_grad, None


class LateralInhibitionLayer(nn.Module):
    """
    Neural Lateral Inhibition Layer.

    Implements: Y = X * Diag(H(X * ZeroDiag(W^T) + b))

    The layer acts as a learned binary gate on embedding dimensions.
    Each dimension's gate value is determined by a weighted combination
    of OTHER dimensions (diagonal zeroed out = no self-connections),
    passed through a Heaviside step function.

    This effectively creates a sparse, context-dependent representation
    where dimensions that receive strong lateral inhibition are masked out.

    Args:
        hidden_size: Dimension of the input embeddings (e.g., 768 for BERT-base).
        beta: Steepness parameter for surrogate gradient sigmoid.
              Higher values make the surrogate closer to the true Heaviside step.
              Default: 10.0 (as commonly used in the literature).
    """

    def __init__(self, hidden_size: int, beta: float = 10.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.beta = beta

        # Weight matrix W: (hidden_size, hidden_size)
        # Learns cross-dimensional inhibition patterns
        self.weight = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))

        # Initialize weights with Xavier uniform
        nn.init.xavier_uniform_(self.weight)

        # Diagonal mask buffer: 1s everywhere except diagonal (0s on diagonal)
        # This implements ZeroDiag — preventing self-connections
        diagonal_mask = 1.0 - torch.eye(hidden_size)
        self.register_buffer("diagonal_mask", diagonal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply lateral inhibition to input embeddings.

        Steps:
        1. Compute ZeroDiag(W^T): zero out diagonal of transposed weight matrix
        2. Compute lateral signal: X @ ZeroDiag(W^T) + b
        3. Apply Heaviside: binary gate (1 if signal > 0, else 0)
        4. Apply gate: element-wise multiply input with gate

        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_size)

        Returns:
            Gated tensor of same shape, with inhibited dimensions zeroed out.
        """
        # Step 1: ZeroDiag(W^T) — zero diagonal of transposed weights
        w_t_zero_diag = self.weight.t() * self.diagonal_mask

        # Step 2: Linear transformation without self-connections
        # x: (batch, seq_len, hidden_size)
        # w_t_zero_diag: (hidden_size, hidden_size)
        inhibition_signal = torch.matmul(x, w_t_zero_diag) + self.bias

        # Step 3: Heaviside step function with surrogate gradient
        gate = SurrogateHeaviside.apply(inhibition_signal, self.beta)

        # Step 4: Element-wise gating (Diag operation = element-wise multiply)
        output = x * gate

        return output

    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}, beta={self.beta}"
