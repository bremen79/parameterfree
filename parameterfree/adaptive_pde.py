# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""Second-order PDE learning (Zhang, Yang, Cutkosky, Paschalidis, ALT 2024)."""

import math

import torch

from .base import BatchedAlgorithm, BatchedOptimizer
from .pde import _dawson_ratio


def _magnitude(variance, s, epsilon, alpha, G):
    """Partial derivative in S of Phi(V, S), including the change of variables.

    Equations (6) and Appendix B of arXiv:2309.16044v2: x=V+z+k*S,
    k=2*G, z=(12*alpha+4)/(2*alpha-1)*G**2, r=S/sqrt(4*alpha*x).
    The derivative is epsilon*exp(r*r)*(S*Dawson(r)/r-alpha*k)
    / sqrt(4*alpha*x). Keep its sign for the surrogate-loss reduction;
    projecting to R_+ happens only when constructing the actual prediction.
    """
    k = 2 * G
    shift = (12 * alpha + 4) / (2 * alpha - 1) * G**2
    x = variance + shift + k * s
    denominator = 2 * math.sqrt(alpha) * x.sqrt()
    r = s / denominator
    factor = s * _dawson_ratio(r.abs()) - alpha * k
    # Log scaling avoids overflowing exp(r*r) when epsilon is small but the
    # final derivative is representable. log(0) gives an exact zero prediction.
    log_absolute = math.log(epsilon) + r.square() + factor.abs().log() - denominator.log()
    return factor.sign() * log_absolute.exp()


class AdaptivePDEAlgorithm(BatchedAlgorithm):
    """Section 5 of arXiv:2309.16044v2, with Algorithms 1–2 as subroutine.

    One Euclidean direction and one potential-based magnitude are shared by
    all parameters. The hint for round t is G_{t-1}; feedback is first clipped
    to g_t G_{t-1}/G_t. Predictions are projected onto expanding balls centered
    at the initial parameters, with radius sqrt(max_{s<t} B_s), where
    B_s = sum_{i<=s} ||g_i|| / G_s. Only past gradients determine a prediction.
    The constraint feedback is the norm-preserving reduction of Cutkosky
    (2020), Algorithm 1 / Theorem 2, cited in Section 5. Its feedback then feeds
    Algorithm 2, including its nonnegative-magnitude surrogate.

    No initial Lipschitz estimate is needed: the first nonzero gradient sets
    the scale and has zero clipped feedback. Entirely zero rounds pause the
    joint learner. Missing components are zero feedback, not separate learners.
    """

    skip_zero_gradients = True
    supports_coordinatewise = False

    def __init__(self, epsilon=1.0, alpha=1.0):
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError('epsilon must be finite and positive')
        if not math.isfinite(alpha) or alpha <= .5:
            raise ValueError('alpha must be finite and greater than 1/2')
        self.config = dict(epsilon=float(epsilon), alpha=float(alpha))

    def init_state(self, initial_point):
        scalar = initial_point.new_zeros((initial_point.shape[0], 1))
        return dict(anchor=initial_point.clone(), direction=torch.zeros_like(initial_point),
                    s=scalar.clone(), variance=scalar.clone(), magnitude=scalar.clone(),
                    gradient_variance=scalar.clone(), max_norm=scalar.clone(),
                    norm_sum=scalar.clone(), max_b=scalar.clone())

    def update(self, state, point, gradient):
        norm = torch.linalg.vector_norm(gradient, dim=-1, keepdim=True)
        hint = torch.maximum(state['max_norm'], norm)
        safe_hint = torch.where(hint > 0, hint, torch.ones_like(hint))
        clipped = gradient * (state['max_norm'] / safe_hint)
        # Direction is inside the unit ball. Its unit normal also defines the
        # constraint correction when the unconstrained magnitude exceeds radius.
        direction = state['direction']
        direction_norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        normal = direction / torch.where(direction_norm > 0, direction_norm,
                                         torch.ones_like(direction_norm))
        radial_loss = (clipped * normal).sum(dim=-1, keepdim=True)
        outside = state['magnitude'].clamp(min=0) * direction_norm > state['max_b'].sqrt()
        feedback = clipped - torch.where(outside & (radial_loss < 0), radial_loss,
                                         torch.zeros_like(radial_loss)) * normal
        loss = (feedback * direction).sum(dim=-1, keepdim=True)
        surrogate = torch.where((state['magnitude'] >= 0) | (loss <= 0), loss,
                                torch.zeros_like(loss))
        s = state['s'] - surrogate
        variance = state['variance'] + surrogate.square()
        magnitude = _magnitude(variance, s, G=safe_hint, **self.config)
        magnitude = torch.where(hint > 0, magnitude, torch.zeros_like(magnitude))
        gradient_variance = state['gradient_variance'] + feedback.square().sum(dim=-1, keepdim=True)
        safe_variance = torch.where(gradient_variance > 0, gradient_variance,
                                    torch.ones_like(gradient_variance))
        direction = direction - math.sqrt(2) * feedback / safe_variance.sqrt()
        direction_norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        direction = direction / direction_norm.clamp(min=1)
        norm_sum = state['norm_sum'] + norm
        max_b = torch.maximum(state['max_b'], norm_sum / safe_hint)
        # Project the scalar magnitude before forming the vector. Squaring a
        # large but finite raw prediction in vector_norm can overflow and turn
        # a boundary prediction into zero (or NaN) even though the ball is small.
        direction_norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        safe_norm = torch.where(direction_norm > 0, direction_norm,
                                torch.ones_like(direction_norm))
        bounded_magnitude = torch.minimum(magnitude.clamp(min=0), max_b.sqrt() / safe_norm)
        prediction = state['anchor'] + direction * bounded_magnitude
        candidate = dict(anchor=state['anchor'], direction=direction, s=s, variance=variance,
                         magnitude=magnitude, gradient_variance=gradient_variance,
                         max_norm=hint, norm_sum=norm_sum, max_b=max_b)
        return candidate, prediction


class AdaptivePDE(BatchedOptimizer):
    """Vector AdaptivePDE with unknown Lipschitz constant (ALT 2024, Section 5).

    Uses running-max gradient clipping and expanding prediction constraints;
    no caller-supplied gradient bound or coordinate-wise version is needed.
    epsilon > 0 is a shared regret budget, alpha > 1/2 controls discretization.
    Defaults are epsilon=1, alpha=1. The initial parameters are the anchor.
    See AdaptivePDEAlgorithm for the two nested reductions and state semantics.
    """

    algorithm_type = AdaptivePDEAlgorithm

    def __init__(self, params, epsilon=1.0, alpha=1.0, weight_decay=0.0,
                 error_if_nonfinite=True, compile=False, max_grad_norm=None, foreach=None):
        super().__init__(params, AdaptivePDEAlgorithm(epsilon, alpha),
                         weight_decay=weight_decay, error_if_nonfinite=error_if_nonfinite,
                         compile=compile, max_grad_norm=max_grad_norm, foreach=foreach)
