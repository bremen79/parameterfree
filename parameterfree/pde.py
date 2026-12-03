# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""Scalar PDE-based online learning (Zhang, Cutkosky, Paschalidis, ICML 2022)."""

import math

import torch

from .base import BatchedAlgorithm


# Chebyshev interpolants of exp(-x*x) * integral_0^x exp(v*v) dv / x,
# with the continuous value 1 at zero. Generated from the defining integral
# using 90-digit arithmetic at 28 Chebyshev nodes on each indicated interval.
# These numerical coefficients do not require an external special-function library.
_DAWSON_0_2 = (
    0.5688655125235205, -0.4695172419642825, 0.017589614911438237,
    0.046227628401004806, -0.012110503811869327, -0.0013170133166831547,
    0.0010369114826524113, -6.63599760354217e-05, -4.76976788417842e-05,
    8.533236690923982e-06, 1.269706462306042e-06, -4.658280035202297e-07,
    -9.017952989327413e-09, 1.7136121936602295e-08, -9.394392802195326e-10,
    -4.67231509905646e-10, 5.6947414305031453e-11, 9.494352992532966e-12,
    -2.0226992849871895e-12, -1.282073243878645e-13, 5.439157927458956e-14,
    2.781161316132442e-16, -1.1899812285471e-15, 4.658661841070335e-17,
    2.174649391544905e-17, -1.772833453894838e-18, -3.324156241076637e-19,
    4.489169580287339e-20,
)

_DAWSON_2_4 = (
    0.07447364896298447, -0.054752690047137106, 0.016018288367177298,
    -0.004227770372972823, 0.0009914979731442345, -0.00018803942550365865,
    2.171966049840685e-05, 1.513699761874152e-06, -1.5121315365586986e-06,
    3.9209535585990394e-07, -4.778641295996862e-08, -2.6051706198202027e-09,
    2.3254567151205193e-09, -4.305280564430987e-10, 1.633325624318474e-11,
    9.625167445070587e-12, -2.2319783576071053e-12, 1.3057496529931279e-13,
    3.5295129076003963e-14, -8.688850984162517e-15, 4.75939569049497e-16,
    1.2507720758064694e-16, -2.7104626025718732e-17, 9.721377739966544e-19,
    4.107478247491851e-19, -6.762134622715922e-20, 3.1252059104680195e-22,
    1.1604418715790841e-21,
)

_DAWSON_4_8 = (
    0.016940926876748124, -0.011490312116101839, 0.003000563171474205,
    -0.0007051783244133039, 0.00015698132020702135, -3.390462077684555e-05,
    7.2041242842298405e-06, -1.520632267136695e-06, 3.214144389293832e-07,
    -6.855207123760476e-08, 1.486793702959876e-08, -3.3026779009879094e-09,
    7.545520934716417e-10, -1.7681336558002631e-10, 4.190654607598947e-11,
    -9.765479851692414e-12, 2.1331290418680315e-12, -3.9908260945304315e-13,
    4.809814502817729e-14, 5.0059491541518895e-15, -5.9223445808764764e-15,
    2.470006055560238e-15, -7.350226644049978e-16, 1.641748398643258e-16,
    -2.344924251647666e-17, -5.441976340108511e-19, 1.6787892660033594e-18,
    -6.169254520935268e-19,
)


def _chebyshev(x, coefficients):
    previous, older = torch.zeros_like(x), torch.zeros_like(x)
    for coefficient in reversed(coefficients[1:]):
        current = 2 * x * previous - older + coefficient
        older, previous = previous, current
    return x * previous - older + coefficients[0]


def _dawson_ratio(x):
    """Dawson(x)/x for nonnegative x, including its continuous value at zero."""
    first = _chebyshev(x.clamp(max=2) - 1, _DAWSON_0_2)
    second = _chebyshev(x.clamp(min=2, max=4) - 3, _DAWSON_2_4)
    third = _chebyshev(x.clamp(min=4, max=8) / 2 - 3, _DAWSON_4_8)
    inverse = 0.5 / x.clamp(min=8).square()
    # Large-x asymptotic series: (2n-1)!! / (2*x*x)**(n+1).
    coefficient = 1
    coefficients = [coefficient]
    for n in range(1, 21):
        coefficient *= 2 * n - 1
        coefficients.append(float(coefficient))
    tail = torch.zeros_like(x) + coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        tail = tail * inverse + coefficient
    tail = tail * inverse
    return torch.where(x < 2, first, torch.where(x < 4, second,
                       torch.where(x < 8, third, tail)))


def _prediction(t, s, C):
    """Stable finite difference of V_{1/2}(t, s) at s +/- 1.

    For h=1/sqrt(2t), z=s*h, k=s/t, b=h*h, the mean of
    I(z+v), v in [-h,h], is exp(z*z) * (Dawson(z) + h*J),
    where J=integral_0^1 (1-r)*exp(b*r*r)*sinh(k*r) dr.
    Factoring out z avoids cancellation near zero. Expanding the integrand
    gives a positive recurrence; 13 odd terms suffice on the reachable domain
    t >= 2, |s| <= t-1. This evaluates the discrete prediction, not V's
    continuous derivative.
    """
    time = t.to(s.dtype).unsqueeze(-1)
    inverse_time = time.reciprocal()
    b = 0.5 * inverse_time
    k_squared = (s * inverse_time).square()
    even = torch.ones_like(s)
    odd = torch.ones_like(s)
    correction = odd / 6
    for n in range(1, 13):
        even = (k_squared * odd + 2 * b * even) / (2 * n)
        odd = (even + 2 * b * odd) / (2 * n + 1)
        correction = correction + odd / ((2 * n + 2) * (2 * n + 3))
    z = s.abs() * b.sqrt()
    ratio = _dawson_ratio(z) + inverse_time * correction
    log_scale = math.log(C) + z.square() - 0.5 * time.log() + ratio.log()
    displacement = s * log_scale.exp()
    return torch.where(s == 0, torch.zeros_like(s), displacement)


class PDE(BatchedAlgorithm):
    """Scalar V_{1/2} rule from Algorithm 5 of arXiv:2201.07877v2.

    Use CoordinateWise(PDE, params, C=1.0); no vector optimizer is provided.
    Each effective gradient must be in [-1, 1]. The wrapper's optional
    max_grad_norm=1.0 applies global Linf clipping before decay and lr scaling.
    C > 0 is a per-coordinate regret-budget scale, not initial coin wealth.

    The parameter at construction is the fixed anchor. Explicit zero-gradient
    rounds advance the integer clock as in the paper; missing gradients pause
    the affected learners. Predictions use the discrete potential difference
    at the next round, evaluated entirely in the parameter dtype on its device.
    """

    supports_tensor_lists = True
    shared_coordinate_state_keys = ('t',)

    def __init__(self, C=1.0):
        if not math.isfinite(C) or C <= 0:
            raise ValueError('C must be finite and positive')
        self.config = dict(C=float(C))

    def init_state(self, initial_point):
        if initial_point.shape[-1] != 1:
            raise ValueError('PDE supports scalar learners only; use CoordinateWise(PDE, params)')
        return dict(anchor=initial_point.clone(), s=torch.zeros_like(initial_point),
                    t=torch.ones(initial_point.shape[0], dtype=torch.int64,
                                 device=initial_point.device))

    def update(self, state, point, gradient):
        s = state['s'] - gradient
        t = state['t'] + 1
        prediction = state['anchor'] + _prediction(t, s, self.config['C'])
        return dict(anchor=state['anchor'], s=s, t=t), prediction

