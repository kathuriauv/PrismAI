"""
models/classifier.py
====================
Two components:

A. MahalanobisClassifier
   - Maintains a learnable mean (μ_c) and log-diagonal covariance (Σ_c)
     per class in the latent space.
   - Classifies by measuring Mahalanobis distance from the fused feature
     to each class distribution.
   - Handles overlapping / mixed emotions naturally — the logit is a
     smooth function of distance rather than a hard linear boundary.

B. GradientReversal + DomainDiscriminator
   - The GRL (gradient reversal layer) multiplies gradients by -λ
     during the backward pass, forcing the upstream encoders to produce
     features that are indistinguishable across IEMOCAP and MELD.
   - The DomainDiscriminator tries to predict which dataset a sample
     came from.  Because its gradients are reversed, the encoders are
     pushed to fool it → domain-invariant emotion representations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


# ─────────────────────────────────────────────────────────────
# A.  Mahalanobis Classifier
# ─────────────────────────────────────────────────────────────
class MahalanobisClassifier(nn.Module):
    """
    Parametric Mahalanobis distance classifier.

    For class c with feature f:
        d²(f, c) = (f - μ_c)ᵀ Σ_c⁻¹ (f - μ_c)

    We use a diagonal covariance for efficiency:
        Σ_c = diag(exp(log_sigma_c²))
    The exp ensures positivity; log-scale is numerically stable.

    Logits = -d²(f, c) / temperature  (negative → higher = closer = more likely)
    """

    def __init__(self, num_classes: int, feature_dim: int, temperature: float = 0.07):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.temperature = temperature

        # Learnable class-prototype means — shape (num_classes, feature_dim)
        self.class_means = nn.Parameter(
            torch.randn(num_classes, feature_dim) * 0.01
        )

        # Learnable log(σ²) per class — diagonal covariance
        # Init to 0 → σ²=1 → standard Euclidean distance at start
        self.log_class_vars = nn.Parameter(
            torch.zeros(num_classes, feature_dim)
        )

    def mahalanobis_distance(self, features: torch.Tensor) -> torch.Tensor:
        """
        Computes squared Mahalanobis distance from each sample to each class.

        Args:
            features: (B, feature_dim)
        Returns:
            distances: (B, num_classes)
        """
        # Clamp variance to avoid division by zero or explosive values
        variances = torch.exp(self.log_class_vars).clamp(min=1e-6)  # (C, D)

        # (B, 1, D) - (1, C, D) = (B, C, D)
        diff = features.unsqueeze(1) - self.class_means.unsqueeze(0)

        # Mahalanobis: sum of (diff² / σ²) over feature dim
        mahal = (diff ** 2 / variances.unsqueeze(0)).sum(dim=-1)  # (B, C)

        return mahal

    def forward(self, features: torch.Tensor):
        """
        Args:
            features: (B, feature_dim)
        Returns:
            logits: (B, num_classes)   — negative scaled distances
            distances: (B, num_classes) — raw distances (for uncertainty)
        """
        distances = self.mahalanobis_distance(features)  # (B, C)
        logits = -distances / self.temperature            # closer = higher logit
        return logits, distances

    @torch.no_grad()
    def update_class_means(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        momentum: float = 0.9,
    ):
        """
        Exponential moving average update of class means.
        Call during training after each batch for stable prototypes.
        Not part of forward pass — call explicitly in train loop.
        """
        for c in range(self.num_classes):
            mask = labels == c
            if mask.sum() == 0:
                continue
            class_feat_mean = features[mask].mean(dim=0)
            self.class_means.data[c] = (
                momentum * self.class_means.data[c]
                + (1 - momentum) * class_feat_mean
            )


# ─────────────────────────────────────────────────────────────
# B.  Gradient Reversal Layer + Domain Discriminator
# ─────────────────────────────────────────────────────────────
class GradientReversalFunction(Function):
    """
    Custom autograd function.
    Forward:  identity (pass tensor through unchanged)
    Backward: multiply gradient by -lambda_grl

    This is the mathematical trick that turns a domain classifier into
    a domain-confounding signal for the upstream encoders.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_grl: float) -> torch.Tensor:
        ctx.lambda_grl = lambda_grl
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # Reverse + scale the gradient; return None for lambda_grl (not a tensor)
        return -ctx.lambda_grl * grad_output, None


class GradientReversal(nn.Module):
    """
    Thin wrapper around GradientReversalFunction.

    lambda_grl is annealed from 0 → 1 during training via the
    standard DANN schedule:
        λ(p) = 2 / (1 + exp(-10p)) - 1
    where p = current_step / total_steps  ∈ [0, 1]
    """

    def __init__(self, lambda_grl: float = 1.0):
        super().__init__()
        self.lambda_grl = lambda_grl

    def set_lambda(self, lambda_grl: float):
        self.lambda_grl = lambda_grl

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.lambda_grl)


class DomainDiscriminator(nn.Module):
    """
    Binary classifier: predicts whether a sample is from
    IEMOCAP (0) or MELD (1).

    Sits downstream of the GRL so that encoder gradients are
    reversed — encoders are penalised for making this easy.
    """

    def __init__(self, feature_dim: int, hidden_dim: int, lambda_grl: float = 1.0):
        super().__init__()
        self.grl = GradientReversal(lambda_grl)

        self.discriminator = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 2),  # 2 domains
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, feature_dim)
        Returns:
            domain_logits: (B, 2)  — logits for [IEMOCAP, MELD]
        """
        reversed_feat = self.grl(features)
        return self.discriminator(reversed_feat)

    def set_lambda(self, lambda_grl: float):
        """Call from train loop to anneal GRL strength."""
        self.grl.set_lambda(lambda_grl)
