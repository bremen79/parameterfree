# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""Compare the tensor update with the paper's potential in high precision."""

import copy
from decimal import Decimal, localcontext
import math
import random
import unittest
from unittest.mock import patch

import torch

from parameterfree import BatchedOptimizer, CoordinateWise, PDE
from parameterfree.pde import _prediction


def potential(t, s, C):
    # Independent positive series for integral_0^z exp(v*v) dv, followed by
    # the defining potential. Decimal precision avoids cancellation in V+ - V-.
    time, value, budget = Decimal(t), Decimal(s), Decimal(C)
    z = value / (2 * time).sqrt()
    a = z * z
    term = total = Decimal(1)
    for n in range(1, 5000):
        term *= a / n
        addition = term / (2 * n + 1)
        total += addition
        if abs(addition) <= abs(total) * Decimal('1e-75'):
            break
    else:
        raise AssertionError('Reference integral did not converge')
    integral = z * total
    return budget * time.sqrt() * (2 * z * integral - a.exp())


def prediction(t, s, C):
    with localcontext() as context:
        context.prec = 100
        s = Decimal(s)
        return float((potential(t, s + 1, C) - potential(t, s - 1, C)) / 2)


class PDETests(unittest.TestCase):
    def test_discrete_prediction_against_defining_potential(self):
        cases = [(2, 0., 1.), (2, 1e-12, .3), (2, -1., 1.), (10, 9., .7),
                 (10**12, 1., 1.), (10**12, 1e6, .1),
                 (200, 199., 1e-20), (2000, 1999., 1e-300)]
        for boundary in (2., 4., 8.):
            for shift in (-1e-8, 0., 1e-8):
                cases.append((1000, (boundary + shift) * math.sqrt(2000), .5))
        for t, s, C in cases:
            expected = prediction(t, s, C)
            for dtype in (torch.float32, torch.float64):
                if dtype == torch.float32 and (abs(expected) > 1e37 or C < 1e-100):
                    continue
                with self.subTest(t=t, s=s, C=C, dtype=dtype):
                    rounded_s = torch.tensor([[s]], dtype=dtype)
                    expected = prediction(t, rounded_s.item(), C)
                    actual = _prediction(torch.tensor([t]), rounded_s, C).item()
                    if expected == 0:
                        self.assertEqual(actual, 0.)
                    else:
                        tolerance = 3e-5 if dtype == torch.float32 else 2e-12
                        self.assertLessEqual(abs(actual / expected - 1), tolerance)

    def test_trajectory_and_wealth_bound(self):
        generator = random.Random(13)
        for gradients in ([1., -1.] * 20, [1.] * 40,
                          [generator.uniform(-1, 1) for _ in range(60)]):
            p = torch.nn.Parameter(torch.tensor([2.5], dtype=torch.float64))
            optimizer = CoordinateWise(PDE, [p], C=.2)
            cumulative_loss, total_gradient = 0., 0.
            for t, gradient in enumerate(gradients, 1):
                cumulative_loss += gradient * (p.item() - 2.5)
                total_gradient += gradient
                p.grad = torch.tensor([gradient], dtype=p.dtype)
                optimizer.step()
                self.assertAlmostEqual(p.item() - 2.5, prediction(t + 1, -total_gradient, .2),
                                       delta=2e-12 * max(1., abs(p.item())))
                # This potential lower bound on wealth implies comparator regret
                # guarantees simultaneously for every comparator via Fenchel duality.
                with localcontext() as context:
                    context.prec = 100
                    lower_bound = float(potential(t, -total_gradient, .2))
                self.assertGreaterEqual(-cumulative_loss + 1e-10 * max(1., abs(lower_bound)),
                                        lower_bound)

    def test_groups_missing_and_explicit_zero_feedback(self):
        p = torch.nn.Parameter(torch.tensor([[1., -2.], [3., 4.]], dtype=torch.float64).T)
        q = torch.nn.Parameter(torch.tensor([.5], dtype=torch.float64))
        optimizer = CoordinateWise(PDE, [dict(params=[p], lr=.3, weight_decay=.1),
                                         dict(params=[q], lr=.7)], C=.3)
        copies = [torch.nn.Parameter(value.detach().clone()) for value in (p, q)]
        reference = CoordinateWise(PDE, copies, C=.3)
        for step in range(5):
            p.grad = torch.full_like(p, .2 if step % 2 else 0.)
            q.grad = None if step in (1, 3) else torch.full_like(q, .1)
            saved = p.grad.clone()
            copies[0].grad = .3 * (p.grad + .1 * p.detach())
            copies[1].grad = None if q.grad is None else .7 * q.grad
            optimizer.step()
            reference.step()
            torch.testing.assert_close(p.grad, saved, rtol=0, atol=0)
            for actual, expected in zip((p, q), copies):
                torch.testing.assert_close(actual, expected)
        state, point = copy.deepcopy(optimizer.learner_state), q.detach().clone()
        p.grad, q.grad = None, torch.zeros_like(q)
        optimizer.step()
        self.assertEqual(optimizer.learner_state['t'][-1].item(), state['t'][-1].item() + 1)
        torch.testing.assert_close(optimizer.learner_state['t'][:-1], state['t'][:-1])
        self.assertFalse(torch.equal(point, q))

    def test_packed_tensor_list_foreach_and_checkpoint_agree(self):
        for dtype in (torch.float32, torch.float64):
            points = [[torch.nn.Parameter(torch.tensor([[1., -2.], [3., 4.]], dtype=dtype).T),
                       torch.nn.Parameter(torch.tensor(.5, dtype=dtype))] for _ in range(3)]
            optimizers = [CoordinateWise(PDE, params, C=.2, foreach=index == 1,
                                         error_if_nonfinite=index != 1)
                          for index, params in enumerate(points)]
            packed = optimizers[-1]
            packed.state['learner'] = packed.learner_state
            del packed.state['blocks']
            packed._use_tensor_lists = False
            packed._update = packed._packed_functional_step
            for step in range(6):
                for params, optimizer in zip(points, optimizers):
                    params[0].grad = torch.full_like(params[0], (0., .1, -.2)[step % 3])
                    params[1].grad = None if step == 2 else torch.full_like(params[1], -.3)
                    optimizer.step()
                for params, optimizer in zip(points[1:], optimizers[1:]):
                    for p, q in zip(points[0], params):
                        torch.testing.assert_close(p, q)
                    for key, value in optimizers[0].learner_state.items():
                        torch.testing.assert_close(value, optimizer.learner_state[key])
            copies = [torch.nn.Parameter(p.detach().clone()) for p in points[0]]
            resumed = CoordinateWise(PDE, copies, C=2.)
            resumed.load_state_dict(copy.deepcopy(optimizers[0].state_dict()))
            self.assertEqual(resumed.algorithm.config, dict(C=.2))
            for params, optimizer in ((points[0], optimizers[0]), (copies, resumed)):
                for p in params:
                    p.grad = torch.full_like(p, -.2)
                optimizer.step()
            for p, q in zip(points[0], copies):
                torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_invalid_update_is_atomic_and_anchor_is_preserved(self):
        p, q = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(1))
        optimizer = CoordinateWise(PDE, [p, q])
        p.grad, q.grad = torch.full_like(p, .1), torch.full_like(q, -.2)
        optimizer.step()
        before = copy.deepcopy(optimizer.learner_state)
        previous = [value.detach().clone() for value in (p, q)]
        q.grad.fill_(float('nan'))
        with self.assertRaisesRegex(RuntimeError, 'non-finite'):
            optimizer.step()
        for key, value in before.items():
            torch.testing.assert_close(value, optimizer.learner_state[key], rtol=0, atol=0)
        for p, q in zip((p, q), previous):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        torch.testing.assert_close(optimizer.learner_state['anchor'], torch.ones(3, 1))
        for C in (0., -1., float('nan'), float('inf')):
            with self.assertRaisesRegex(ValueError, 'C'):
                PDE(C=C)
        with self.assertRaisesRegex(ValueError, 'scalar learners'):
            BatchedOptimizer([torch.nn.Parameter(torch.ones(2))], PDE())

    @unittest.skipUnless(hasattr(torch, 'compile'), 'torch.compile is unavailable')
    def test_compiled_update_matches_eager(self):
        compiler = torch.compile
        for checked in (False, True):
            p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
            q = torch.nn.Parameter(p.detach().clone())
            with patch('torch.compile', side_effect=lambda fn, **kw:
                       compiler(fn, backend='eager', **kw)):
                actual = CoordinateWise(PDE, [p], compile=True, foreach=True,
                                        error_if_nonfinite=checked)
            expected = CoordinateWise(PDE, [q], error_if_nonfinite=checked)
            for gradient in ([.1, 0.], [0., -.2], None, [0., 0.]):
                p.grad = None if gradient is None else torch.tensor(gradient, dtype=p.dtype)
                q.grad = None if p.grad is None else p.grad.clone()
                actual.step()
                expected.step()
                torch.testing.assert_close(p, q)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_matches_cpu(self):
        p = torch.nn.Parameter(torch.tensor([1., -2.]))
        q = torch.nn.Parameter(p.detach().cuda())
        actual = CoordinateWise(PDE, [q], foreach=True)
        expected = CoordinateWise(PDE, [p])
        for gradient in ([.1, 0.], [0., -.2], [0., 0.]):
            p.grad = torch.tensor(gradient)
            q.grad = p.grad.cuda()
            actual.step()
            expected.step()
            torch.testing.assert_close(p, q.cpu())


if __name__ == '__main__':
    unittest.main()
