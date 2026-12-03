# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

import copy
from functools import partial
import unittest

import torch

from parameterfree import COCOB, KT, ConicFTRL, CoordinateWise


def cocob_foreach_modes():
    # Match COCOB's capability check. PyTorch 1.9 lacks _foreach_copy_,
    # but must still exercise every per-tensor regression below.
    supported = all(hasattr(torch, name) for name in (
        '_foreach_abs', '_foreach_maximum', '_foreach_addcmul', '_foreach_copy_'))
    return (False, True) if supported else (False,)


class OptimizerTests(unittest.TestCase):
    def test_kt_zero_effective_rounds_match_omitting_them(self):
        modes = (False, True) if all(hasattr(torch, name) for name in (
            '_foreach_add', '_foreach_sub', '_foreach_mul', '_foreach_copy_')) else (False,)
        for foreach in modes:
            for checked in (False, True):
                with self.subTest(foreach=foreach, checked=checked):
                    points = [torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64)),
                              torch.nn.Parameter(torch.tensor([3.], dtype=torch.float64))]
                    optimizer = KT(points, w=0.5, foreach=foreach, error_if_nonfinite=checked)
                    for p in points:
                        p.grad = torch.full_like(p, 0.1)
                    optimizer.step()
                    checkpoint = copy.deepcopy(optimizer.state_dict())
                    before = copy.deepcopy(optimizer.learner_state)
                    copies = [torch.nn.Parameter(p.detach().clone()) for p in points]
                    reference = KT(copies, foreach=foreach, error_if_nonfinite=checked)
                    reference.load_state_dict(checkpoint)
                    for round_type in ('zero', 'missing', 'lr_zero'):
                        for p in points:
                            p.grad = (None if round_type == 'missing' else
                                      torch.full_like(p, 1. if round_type == 'lr_zero' else 0.))
                        optimizer.param_groups[0]['lr'] = 0. if round_type == 'lr_zero' else 1.
                        optimizer.param_groups[0]['weight_decay'] = 0.1 if round_type == 'lr_zero' else 0.
                        optimizer.step()
                        for p, q in zip(points, copies):
                            torch.testing.assert_close(p, q, rtol=0, atol=0)
                        for key, value in before.items():
                            torch.testing.assert_close(optimizer.learner_state[key], value, rtol=0, atol=0)
                    optimizer.param_groups[0].update(lr=1., weight_decay=0.)
                    for params, opt in ((points, optimizer), (copies, reference)):
                        for p in params:
                            p.grad = torch.full_like(p, -0.2)
                        opt.step()
                    for p, q in zip(points, copies):
                        torch.testing.assert_close(p, q, rtol=0, atol=0)
                    for key, value in reference.learner_state.items():
                        torch.testing.assert_close(optimizer.learner_state[key], value, rtol=0, atol=0)

    def test_quadratic_optimization(self):
        for optimizer_type in (COCOB, KT, partial(CoordinateWise, KT), ConicFTRL):
            with self.subTest(optimizer=optimizer_type):
                parameter = torch.nn.Parameter(torch.tensor([1.0]))
                optimizer = optimizer_type([parameter])
                for _ in range(5):
                    optimizer.zero_grad()
                    loss = 0.1 * parameter.square().sum()
                    loss.backward()
                    optimizer.step()
                self.assertTrue(torch.isfinite(parameter).all())
                self.assertLess(parameter.square().item(), 1.0)

    def test_kt_rejects_negative_wealth(self):
        with self.assertRaisesRegex(ValueError, 'Invalid w value: -1'):
            KT([torch.nn.Parameter(torch.ones(1))], w=-1)

    def test_kt_skips_missing_gradients(self):
        for weight_decay in (0.0, 0.1):
            with self.subTest(weight_decay=weight_decay):
                active = torch.nn.Parameter(torch.ones(1))
                inactive = torch.nn.Parameter(torch.ones(1))
                reference = torch.nn.Parameter(torch.ones(1))
                optimizer = KT([active, inactive], weight_decay=weight_decay)
                reference_optimizer = KT([reference], weight_decay=weight_decay)
                for _ in range(3):
                    active.grad = active.detach().clone() * 0.1
                    reference.grad = reference.detach().clone() * 0.1
                    optimizer.step()
                    reference_optimizer.step()
                torch.testing.assert_close(active, reference)
                torch.testing.assert_close(inactive.detach(), torch.ones(1))
                self.assertIsNone(inactive.grad)

    def test_kt_no_gradients_is_noop(self):
        parameter = torch.nn.Parameter(torch.ones(1))
        optimizer = KT([parameter], weight_decay=0.1)
        optimizer.step()
        torch.testing.assert_close(parameter.detach(), torch.ones(1))
        self.assertEqual(optimizer.learner_state['t'].item(), 1)
        self.assertAlmostEqual(optimizer.learner_state['wealth'].item(), 1e-4)

    def test_checkpoint_continuation(self):
        for optimizer_type in (COCOB, KT, partial(CoordinateWise, KT), ConicFTRL):
            with self.subTest(optimizer=optimizer_type):
                parameter = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
                optimizer = optimizer_type([parameter])
                for _ in range(3):
                    parameter.grad = parameter.detach().clone() * 0.1
                    optimizer.step()

                restored_parameter = torch.nn.Parameter(parameter.detach().clone())
                restored = optimizer_type([restored_parameter])
                restored.load_state_dict(copy.deepcopy(optimizer.state_dict()))
                for _ in range(5):
                    for value, opt in ((parameter, optimizer), (restored_parameter, restored)):
                        value.grad = value.detach().clone() * 0.1
                        opt.step()
                    torch.testing.assert_close(parameter, restored_parameter, rtol=0, atol=0)

    def test_kt_checkpoint_before_first_step(self):
        parameter = torch.nn.Parameter(torch.ones(1))
        optimizer = KT([parameter], w=0.2)
        restored = KT([parameter])
        restored.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        parameter.grad = torch.ones_like(parameter) * 0.1
        restored.step()
        torch.testing.assert_close(parameter.detach(), torch.tensor([0.99]))

    def test_kt_rejects_older_checkpoints(self):
        parameter = torch.nn.Parameter(torch.ones(1))
        optimizer = KT([parameter])
        parameter.grad = torch.ones_like(parameter) * 0.1
        optimizer.step()
        older_checkpoint = copy.deepcopy(optimizer.state_dict())
        del older_checkpoint['algorithm']

        restored = KT([torch.nn.Parameter(torch.ones(1))])
        with self.assertRaisesRegex(ValueError, 'older checkpoints are unsupported'):
            restored.load_state_dict(older_checkpoint)
        self.assertEqual(restored.learner_state['t'].item(), 1)
        self.assertNotIn('x0', restored.param_groups[0])

    def test_cocob_scale_ratios_and_zero_epsilon(self):
        for foreach in cocob_foreach_modes():
            for checked in (False, True):
                for scale, epsilon in ((0., 0.), (1e-30, 0.), (1e-30, 1e-45), (1e30, 1e-8), (1e37, 1e-8), (1e38, 1e-8)):
                    with self.subTest(foreach=foreach, checked=checked, scale=scale):
                        p = torch.nn.Parameter(torch.zeros(2))
                        opt = COCOB([p], eps=epsilon, foreach=foreach, error_if_nonfinite=checked)
                        p.grad = torch.tensor([scale, 0.])
                        opt.step()
                        expected = -.01 if scale else 0.
                        torch.testing.assert_close(p.detach(), torch.tensor([expected, 0.]))
                        opt.step()
                        expected = -.0202 if scale else 0.
                        torch.testing.assert_close(p.detach(), torch.tensor([expected, 0.]))
                        self.assertTrue(all(torch.isfinite(value).all() for value in opt.state[p].values()))

    def test_cocob_rejects_checkpoint_without_configuration(self):
        p = torch.nn.Parameter(torch.zeros(2))
        optimizer = COCOB([p])
        checkpoint = copy.deepcopy(optimizer.state_dict())
        del checkpoint['cocob']
        with self.assertRaisesRegex(ValueError, 'older checkpoints are unsupported'):
            optimizer.load_state_dict(checkpoint)
        self.assertEqual(dict(optimizer.state), {})

    def test_cocob_scaled_denominator_tracks_independent_double_reference(self):
        generator = torch.Generator().manual_seed(21)
        gradients = torch.randn(80, 3, generator=generator).double()
        scales = torch.tensor([1e-30, .1, 1e20], dtype=torch.float64)
        gradients *= scales
        for alpha in (1., 2., 100.):
            for foreach in cocob_foreach_modes():
                p = torch.nn.Parameter(torch.zeros(3))
                optimizer = COCOB([p], alpha=alpha, foreach=foreach)
                point = torch.zeros(3, dtype=torch.float64)
                scale = torch.full_like(point, 1e-8)
                norm_sum = negative_sum = reward = torch.zeros_like(point)
                for gradient in gradients:
                    # Reference: the original unnormalized mathematical expression,
                    # evaluated in double independently of either optimizer path.
                    g = gradient.float().double()
                    scale = torch.maximum(scale, g.abs())
                    negative_sum = negative_sum - g
                    norm_sum = norm_sum + g.abs()
                    reward = (reward - g * point).clamp(min=0)
                    point = (reward + scale) * negative_sum / (torch.maximum(norm_sum + scale, alpha * scale) * scale)
                    p.grad = g.float()
                    optimizer.step()
                    torch.testing.assert_close(p.double(), point, rtol=2e-5, atol=2e-7)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cocob_cuda_scale_extremes(self):
        for compiled in ((False, True) if hasattr(torch, 'compile') else (False,)):
            for foreach in cocob_foreach_modes():
                for epsilon, gradient in ((0., 0.), (0., 1e-30), (1e-8, 1e37), (1e-8, 1e38), (1e-8, 2e38)):
                    with self.subTest(compiled=compiled, foreach=foreach, gradient=gradient):
                        if compiled:
                            torch._dynamo.reset()
                        p = torch.nn.Parameter(torch.zeros(2, device='cuda'))
                        optimizer = COCOB([p], eps=epsilon, foreach=foreach, compile=compiled)
                        p.grad = torch.tensor([gradient, 0.], device='cuda')
                        optimizer.step()
                        expected = -.01 if gradient else 0.
                        torch.testing.assert_close(p.detach().cpu(), torch.tensor([expected, 0.]))

    def test_cocob_first_rejected_step_preserves_state_and_wrapper_buffers(self):
        for foreach in cocob_foreach_modes():
            p = torch.nn.Parameter(torch.tensor([1., -2.]))
            q = torch.nn.Parameter(torch.ones(1))
            opt = COCOB([p, q], foreach=foreach)
            buffer = torch.tensor([42.])
            opt.state[q]['wrapper_buffer'] = buffer
            before = copy.deepcopy(opt.state_dict())
            p.grad, q.grad = torch.ones_like(p), torch.full_like(q, float('nan'))
            with self.assertRaisesRegex(RuntimeError, 'non-finite'):
                opt.step()
            self.assertNotIn(p, opt.state)
            self.assertEqual(set(opt.state[q]), {'wrapper_buffer'})
            self.assertIs(opt.state[q]['wrapper_buffer'], buffer)
            torch.testing.assert_close(p.detach(), torch.tensor([1., -2.]), rtol=0, atol=0)
            torch.testing.assert_close(q.detach(), torch.ones(1), rtol=0, atol=0)
            self.assertEqual(opt.state_dict()['param_groups'], before['param_groups'])
            q.grad = torch.ones_like(q)
            opt.step()
            self.assertIs(opt.state[q]['wrapper_buffer'], buffer)
            self.assertIn('sum_negative_gradients', opt.state[p])

    def test_cocob_rejects_nonfinite_options_and_invalid_groups(self):
        for name in ('alpha', 'eps', 'weight_decay'):
            for invalid in (float('nan'), float('inf'), -1.):
                with self.subTest(option=name, invalid=invalid), self.assertRaises(ValueError):
                    COCOB([torch.nn.Parameter(torch.ones(1))], **{name: invalid})
        for name in ('lr', 'weight_decay'):
            for invalid in (float('nan'), float('inf'), -1.):
                p = torch.nn.Parameter(torch.ones(1))
                with self.assertRaises(ValueError):
                    COCOB([dict(params=[p], **{name: invalid})])
                opt = COCOB([p])
                p.grad = torch.ones_like(p)
                opt.param_groups[0][name] = invalid
                with self.assertRaises(ValueError):
                    opt.step()
                self.assertEqual(dict(opt.state), {})
        opt = COCOB([torch.nn.Parameter(torch.ones(1))])
        for name in ('alpha', 'eps'):
            checkpoint = copy.deepcopy(opt.state_dict())
            checkpoint['cocob'][name] = float('inf')
            with self.assertRaisesRegex(ValueError, 'checkpoint configuration'):
                opt.load_state_dict(checkpoint)

    def test_kt_rejects_sparse_gradients(self):
        parameter = torch.nn.Parameter(torch.ones(3))
        parameter.grad = torch.sparse_coo_tensor([[0]], [0.1], (3,))
        with self.assertRaisesRegex(RuntimeError, 'sparse gradients'):
            KT([parameter]).step()


if __name__ == '__main__':
    unittest.main()
