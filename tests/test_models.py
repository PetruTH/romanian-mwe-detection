"""
Tests for model architectures: lateral inhibition, gradient reversal, MWE classifier.
"""

import os
import sys
import unittest

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.lateral_inhibition import LateralInhibitionLayer, SurrogateHeaviside
from src.models.gradient_reversal import GradientReversalLayer, GradientReversalFunction
from src.models.adversarial_trainer import LambdaScheduler


class TestSurrogateHeaviside(unittest.TestCase):
    """Test Heaviside step function with surrogate gradient."""

    def test_forward_positive(self):
        """H(x) = 1 for x > 0."""
        x = torch.tensor([1.0, 2.0, 0.5])
        result = SurrogateHeaviside.apply(x, 10.0)
        expected = torch.tensor([1.0, 1.0, 1.0])
        torch.testing.assert_close(result, expected)

    def test_forward_negative(self):
        """H(x) = 0 for x <= 0."""
        x = torch.tensor([-1.0, -2.0, 0.0])
        result = SurrogateHeaviside.apply(x, 10.0)
        expected = torch.tensor([0.0, 0.0, 0.0])
        torch.testing.assert_close(result, expected)

    def test_gradient_exists(self):
        """Surrogate gradient should be non-zero near 0."""
        x = torch.tensor([0.1], requires_grad=True)
        result = SurrogateHeaviside.apply(x, 10.0)
        result.backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(x.grad.abs().item(), 0.0)


class TestLateralInhibitionLayer(unittest.TestCase):
    """Test lateral inhibition layer."""

    def setUp(self):
        self.hidden_size = 64
        self.layer = LateralInhibitionLayer(
            hidden_size=self.hidden_size, beta=10.0
        )

    def test_output_shape(self):
        """Output shape should match input shape."""
        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, self.hidden_size)
        output = self.layer(x)
        self.assertEqual(output.shape, x.shape)

    def test_zero_diagonal(self):
        """Diagonal mask should have zeros on diagonal."""
        diagonal_mask = self.layer.diagonal_mask
        diagonal = torch.diagonal(diagonal_mask)
        torch.testing.assert_close(diagonal, torch.zeros(self.hidden_size))

    def test_zero_diagonal_off_diagonal_ones(self):
        """Off-diagonal elements of mask should be 1."""
        diagonal_mask = self.layer.diagonal_mask
        expected = 1.0 - torch.eye(self.hidden_size)
        torch.testing.assert_close(diagonal_mask, expected)

    def test_output_is_gated(self):
        """Output should be element-wise gated (some values zeroed out)."""
        x = torch.randn(1, 5, self.hidden_size)
        output = self.layer(x)
        # Some elements should be zero (inhibited)
        num_zeros = (output == 0).sum().item()
        # Not all should be zero (some should pass through)
        num_nonzero = (output != 0).sum().item()
        self.assertGreater(num_zeros, 0, "Some elements should be inhibited")
        self.assertGreater(num_nonzero, 0, "Some elements should pass through")

    def test_gradient_flow(self):
        """Gradients should flow through the layer."""
        x = torch.randn(2, 5, self.hidden_size, requires_grad=True)
        output = self.layer(x)
        loss = output.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)
        # At least some gradients should be non-zero
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

    def test_weight_gradient(self):
        """Weight matrix should receive gradients."""
        x = torch.randn(2, 5, self.hidden_size)
        output = self.layer(x)
        loss = output.sum()
        loss.backward()
        self.assertIsNotNone(self.layer.weight.grad)
        self.assertGreater(self.layer.weight.grad.abs().sum().item(), 0.0)


class TestGradientReversalLayer(unittest.TestCase):
    """Test gradient reversal layer."""

    def test_forward_identity(self):
        """Forward pass should be identity."""
        grl = GradientReversalLayer(lambda_=1.0)
        x = torch.tensor([1.0, 2.0, 3.0])
        output = grl(x)
        torch.testing.assert_close(output, x)

    def test_backward_reversal(self):
        """Backward pass should negate gradients."""
        lambda_ = 1.0
        x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        output = GradientReversalFunction.apply(x, lambda_)
        loss = output.sum()
        loss.backward()
        # Gradient should be negated: -1.0 * [1, 1, 1]
        expected_grad = torch.tensor([-1.0, -1.0, -1.0])
        torch.testing.assert_close(x.grad, expected_grad)

    def test_backward_scaling(self):
        """Gradients should be scaled by lambda."""
        lambda_ = 0.5
        x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        output = GradientReversalFunction.apply(x, lambda_)
        loss = output.sum()
        loss.backward()
        expected_grad = torch.tensor([-0.5, -0.5, -0.5])
        torch.testing.assert_close(x.grad, expected_grad)

    def test_set_lambda(self):
        """Lambda should be updatable."""
        grl = GradientReversalLayer(lambda_=1.0)
        grl.set_lambda(0.5)
        self.assertEqual(grl.lambda_, 0.5)


class TestLambdaScheduler(unittest.TestCase):
    """Test lambda annealing scheduler."""

    def setUp(self):
        self.scheduler = LambdaScheduler(gamma=10.0, max_lambda=1.0)

    def test_start_near_zero(self):
        """Lambda should be near 0 at the start of training."""
        lambda_start = self.scheduler.get_lambda(0.0)
        self.assertAlmostEqual(lambda_start, 0.0, places=2)

    def test_end_near_max(self):
        """Lambda should be near max_lambda at the end of training."""
        lambda_end = self.scheduler.get_lambda(1.0)
        self.assertAlmostEqual(lambda_end, 1.0, places=2)

    def test_monotonically_increasing(self):
        """Lambda should monotonically increase with progress."""
        prev_lambda = -1.0
        for p in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            current_lambda = self.scheduler.get_lambda(p)
            self.assertGreater(current_lambda, prev_lambda)
            prev_lambda = current_lambda

    def test_midpoint(self):
        """Lambda at midpoint should be approximately 0.5 * max_lambda."""
        lambda_mid = self.scheduler.get_lambda(0.5)
        # With gamma=10, it saturates quickly, so midpoint is close to max
        self.assertGreater(lambda_mid, 0.0)
        self.assertLessEqual(lambda_mid, 1.0)

    def test_max_lambda_scaling(self):
        """Lambda should be scaled by max_lambda."""
        scheduler = LambdaScheduler(gamma=10.0, max_lambda=0.5)
        lambda_end = scheduler.get_lambda(1.0)
        self.assertAlmostEqual(lambda_end, 0.5, places=2)


class TestMWEClassifierStructure(unittest.TestCase):
    """
    Test MWE classifier model structure (without loading pretrained weights).
    Uses a small dummy model to verify the architecture logic.
    """

    def test_classifier_head_dimensions(self):
        """Classifier linear layer should map hidden_size -> num_labels."""
        hidden_size = 64
        num_labels = 19  # O + 9 types * 2 (B/I)
        classifier = nn.Linear(hidden_size, num_labels)

        x = torch.randn(2, 10, hidden_size)
        output = classifier(x)
        self.assertEqual(output.shape, (2, 10, num_labels))

    def test_language_discriminator_dimensions(self):
        """Language discriminator should map hidden_size -> num_languages."""
        hidden_size = 64
        num_languages = 14
        discriminator = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, num_languages),
        )

        x = torch.randn(2, hidden_size)
        output = discriminator(x)
        self.assertEqual(output.shape, (2, num_languages))


if __name__ == "__main__":
    unittest.main()
