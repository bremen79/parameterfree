# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""Independent high-precision references for the refined PDE discretization."""

import copy
from decimal import Decimal, localcontext
import math
import random
import unittest
from unittest.mock import patch

import torch

from parameterfree import AdaptivePDE, CoordinateWise
from parameterfree.adaptive_pde import AdaptivePDEAlgorithm
from parameterfree.adaptive_pde import _magnitude


def reference_potential_and_derivative(v, s, epsilon=1., alpha=1., G=1.):
    with localcontext() as context:
        context.prec = 90
        v, s, epsilon, alpha, G = map(Decimal, (v, s, epsilon, alpha, G))
        k = 2 * G
        shift = (12 * alpha + 4) / (2 * alpha - 1) * G**2
        x = v + shift + k * s
        r = s / (4 * alpha * x).sqrt()
        term = total = Decimal(1)
        for n in range(1, 10000):
            term *= r * r / n
            addition = term / (2 * n + 1)
            total += addition
            if abs(addition) < abs(total) * Decimal('1e-80'):
                break
        else:
            raise AssertionError('Reference erfi did not converge')
        integral = r * total
        exponential = (r * r).exp()
        potential = epsilon * (alpha * x).sqrt() * (2 * r * integral - exponential)
        derivative = epsilon * (integral - k * alpha.sqrt() / (2 * x.sqrt()) * exponential)
        return float(potential), float(derivative)


class AdaptivePDETests(unittest.TestCase):
    def test_derivative_matches_paper_in_parameter_dtype(self):
        cases = [(0., 0., 1., 1., 1.), (0., -1., .3, .51, 1.),
                 (10., 2., .1, 2., .3), (2., 100., 1e-10, 1., 1.),
                 (1., 10000., 1e-300, 1., 1.)]
        for boundary in (2., 4., 8.):
            for delta in (-1e-8, 0., 1e-8):
                r = boundary + delta
                s = 4 * r*r + math.sqrt((4 * r*r)**2 + 4 * r*r * 17)
                cases.append((1., s, .5, 1., 1.))
        for dtype in (torch.float32, torch.float64):
            for v, s, epsilon, alpha, G in cases:
                if dtype == torch.float32 and epsilon < 1e-100:
                    continue
                with self.subTest(dtype=dtype, s=s, alpha=alpha):
                    variance, total = [torch.tensor([[value]], dtype=dtype) for value in (v, s)]
                    expected = reference_potential_and_derivative(variance.item(), total.item(), epsilon, alpha, G)[1]
                    actual = _magnitude(variance, total, epsilon, alpha, G)
                    self.assertEqual(actual.dtype, dtype)
                    tolerance = 3e-5 if dtype == torch.float32 else 3e-12
                    self.assertAlmostEqual(actual.item() / expected, 1., delta=tolerance)

    def test_vector_unknown_bound_matches_independent_reference(self):
        import numpy as np
        rng = np.random.default_rng(10)
        for dtype, tolerance in ((torch.float32, 2e-5), (torch.float64, 2e-12)):
            anchor = np.array([1., -2., 3.])
            p = torch.nn.Parameter(torch.tensor(anchor, dtype=dtype))
            optimizer = AdaptivePDE([p], epsilon=.2)
            w = np.zeros(3)
            s = v = q = h = norm_sum = max_b = m = 0.
            gradients = [np.zeros(3), np.array([1., 0., 0.])] + [np.array([1., .2, -.3])] * 100
            gradients += [rng.normal(size=3) * (10 if t % 17 == 0 else .1) for t in range(100)]
            constrained = False
            for gradient in gradients:
                norm = np.linalg.norm(gradient)
                if norm:
                    new_h = max(h, norm)
                    g = gradient * h / new_h
                    if max(0., m) * np.linalg.norm(w) > math.sqrt(max_b):
                        constrained = True
                        normal = w / np.linalg.norm(w)
                        g -= min(0., g @ normal) * normal
                    loss = g @ w
                    surrogate = loss if m >= 0 or loss <= 0 else 0.
                    s -= surrogate
                    v += surrogate**2
                    q += g @ g
                    w -= math.sqrt(2) * g / math.sqrt(q if q else 1.)
                    w /= max(1., np.linalg.norm(w))
                    h = new_h
                    m = reference_potential_and_derivative(v, s, .2, 1., h)[1]
                    norm_sum += norm
                    max_b = max(max_b, norm_sum / h)
                raw = w * max(0., m)
                expected = anchor + raw * min(1., math.sqrt(max_b) / max(np.linalg.norm(raw), 1e-300))
                p.grad = torch.tensor(gradient, dtype=dtype)
                untouched = p.grad.clone()
                optimizer.step()
                torch.testing.assert_close(p.grad, untouched, rtol=0, atol=0)
                np.testing.assert_allclose(p.detach().numpy(), expected, rtol=tolerance, atol=tolerance)
                state = optimizer.learner_state
                for key, value in dict(s=s, variance=v, gradient_variance=q, max_norm=h,
                                       norm_sum=norm_sum, max_b=max_b, magnitude=m).items():
                    self.assertAlmostEqual(state[key].item(), value, delta=tolerance * max(1., abs(value)))
                    self.assertEqual(state[key].dtype, dtype)
                self.assertGreaterEqual(state['s'].item(), -h - tolerance)
                self.assertLessEqual((p.detach() - torch.tensor(anchor, dtype=dtype)).norm().item(), math.sqrt(max_b) + tolerance)
            self.assertTrue(constrained)

    def test_large_budget_projects_to_boundary_without_norm_overflow(self):
        # Raw magnitudes are finite, but their squared norm exceeds float32.
        # The constrained prediction should still be a small finite vector.
        for checked in (False, True):
            p = torch.nn.Parameter(torch.tensor([2., -3.]))
            q = torch.nn.Parameter(p.detach().double())
            actual = AdaptivePDE([p], epsilon=1e25, error_if_nonfinite=checked)
            reference = AdaptivePDE([q], epsilon=1e25)
            for _ in range(15):
                p.grad = torch.tensor([1., 0.])
                q.grad = p.grad.double()
                actual.step()
                reference.step()
                torch.testing.assert_close(p.double(), q, rtol=2e-6, atol=2e-6)
            self.assertAlmostEqual((p.detach() - torch.tensor([2., -3.])).norm().item(),
                                   math.sqrt(15), places=5)

    def test_scaling_and_anchor_invariance(self):
        torch.manual_seed(1)
        anchor = torch.tensor([3., -2.], dtype=torch.float64)
        parameters = [torch.nn.Parameter(anchor.clone()) for _ in range(3)]
        optimizers = [AdaptivePDE([p]) for p in parameters]
        for gradient in torch.randn(100, 2, dtype=anchor.dtype):
            for scale, p, opt in zip((.001, 1., 1000.), parameters, optimizers):
                p.grad = scale * gradient
                opt.step()
            for p in parameters[1:]:
                torch.testing.assert_close(p, parameters[0], rtol=1e-11, atol=1e-11)
        self.assertGreater((parameters[0] - anchor).norm().item(), 0)

    def test_zero_missing_groups_checkpoint_and_rejection(self):
        p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
        q = torch.nn.Parameter(torch.tensor([3.], dtype=p.dtype))
        a, b = [torch.nn.Parameter(t.detach().clone()) for t in (p, q)]
        actual = AdaptivePDE([dict(params=[p], lr=.2, weight_decay=.1), dict(params=[q], lr=.3)])
        reference = AdaptivePDE([a, b])
        for _ in range(60):
            p.grad, q.grad = torch.tensor([.5, -.3], dtype=p.dtype), None
            a.grad, b.grad = .2 * (p.grad + .1 * p.detach()), torch.zeros_like(q)
            actual.step(); reference.step()
            torch.testing.assert_close(p, a)
            torch.testing.assert_close(q, b)
        copies = [torch.nn.Parameter(t.detach().clone()) for t in (p, q)]
        resumed = AdaptivePDE([dict(params=[copies[0]]), dict(params=[copies[1]])], epsilon=10.)
        resumed.load_state_dict(copy.deepcopy(actual.state_dict()))
        self.assertEqual(resumed.algorithm.config, actual.algorithm.config)
        for op, pp in ((actual, [p, q]), (resumed, copies)):
            for t in pp:
                t.grad = torch.ones_like(t) * .1
            op.step()
        for t, u in zip((p, q), copies):
            torch.testing.assert_close(t, u)
        snapshot = copy.deepcopy(actual.learner_state)
        saved = p.detach().clone()
        p.grad = torch.full_like(p, float('nan'))
        with self.assertRaises((ValueError, RuntimeError, FloatingPointError)):
            actual.step()
        torch.testing.assert_close(p, saved, rtol=0, atol=0)
        for key in snapshot:
            torch.testing.assert_close(actual.learner_state[key], snapshot[key], rtol=0, atol=0)
        for t in (p, q):
            t.grad = torch.zeros_like(t)
        # Nonzero decay is still effective feedback; use the no-decay copy.
        snapshot = copy.deepcopy(reference.learner_state)
        for t in (a, b):
            t.grad = torch.zeros_like(t)
        reference.step()
        for key in snapshot:
            torch.testing.assert_close(reference.learner_state[key], snapshot[key], rtol=0, atol=0)

    def test_configuration_and_vector_only(self):
        for options in (dict(epsilon=0), dict(epsilon=float('nan')), dict(alpha=.5), dict(alpha=float('inf'))):
            with self.assertRaises(ValueError):
                AdaptivePDEAlgorithm(**options)
        for rule in (AdaptivePDE, AdaptivePDEAlgorithm):
            with self.assertRaisesRegex(ValueError, 'vector mode only'):
                CoordinateWise(rule, [torch.nn.Parameter(torch.zeros(1))])
        p = torch.nn.Parameter(torch.zeros(2))
        opt = AdaptivePDE([p])
        checkpoint = opt.state_dict()
        checkpoint['algorithm']['name'] = 'parameterfree.adaptive_pde.AdaptivePDE'
        checkpoint['algorithm']['coordinatewise'] = True
        with self.assertRaisesRegex(ValueError, 'Checkpoint algorithm/layout mismatch'):
            opt.load_state_dict(checkpoint)
        self.assertFalse(opt.coordinatewise)

    @unittest.skipUnless(hasattr(torch, 'compile'), 'torch.compile unavailable')
    def test_compilation_matches_eager(self):
        compiler = torch.compile
        for checked in (False, True):
            p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
            q = torch.nn.Parameter(p.detach().clone())
            with patch('torch.compile', side_effect=lambda fn, **kw: compiler(fn, backend='eager', **kw)):
                actual = AdaptivePDE([p], compile=True, error_if_nonfinite=checked)
            reference = AdaptivePDE([q])
            for gradient in ([.2, 0.], [.2, -.3], [0., 0.], None, [-.2, .3]):
                p.grad = None if gradient is None else torch.tensor(gradient, dtype=p.dtype)
                q.grad = None if p.grad is None else p.grad.clone()
                actual.step(); reference.step()
                torch.testing.assert_close(p, q)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_matches_cpu(self):
        p = torch.nn.Parameter(torch.tensor([1., -2.]))
        q = torch.nn.Parameter(p.detach().cuda())
        cpu, cuda = AdaptivePDE([p]), AdaptivePDE([q])
        for gradient in torch.randn(100, 2):
            p.grad, q.grad = gradient, gradient.cuda()
            cpu.step(); cuda.step()
            torch.testing.assert_close(p, q.cpu())
