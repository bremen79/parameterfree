# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""Integration tests for the optional, unmodified official reference wrapper."""

import copy
from functools import partial
import importlib.util
import unittest

import torch

from parameterfree import COCOB, KT, ConicFTRL, CoordinateWise, PDE, AdaptivePDE

HAS_SCHEDULEFREE = importlib.util.find_spec('schedulefree') is not None
if HAS_SCHEDULEFREE:
    from schedulefree import ScheduleFreeWrapperReference

FACTORIES = dict(COCOB=COCOB, KT=KT, cKT=partial(CoordinateWise, KT), ConicFTRL=ConicFTRL,
                 cConicFTRL=partial(CoordinateWise, ConicFTRL),
                 cPDE=partial(CoordinateWise, PDE), AdaptivePDE=AdaptivePDE)


def wrap(base, momentum=.9):
    return ScheduleFreeWrapperReference(base, momentum=momentum, weight_lr_power=0,
                                        r=0, weight_decay_at_y=0)


class COCOBWrapperCompatibilityTests(unittest.TestCase):
    def test_foreign_state_does_not_prevent_cocob_initialization(self):
        p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
        q = torch.nn.Parameter(p.detach().clone())
        actual, expected = COCOB([p]), COCOB([q])
        actual.state[p]['external_buffer'] = torch.ones_like(p)
        p.grad, q.grad = torch.full_like(p, .1), torch.full_like(q, .1)
        actual.step()
        expected.step()
        torch.testing.assert_close(p, q, rtol=0, atol=0)
        torch.testing.assert_close(actual.state[p]['external_buffer'], torch.ones_like(p))
        torch.testing.assert_close(actual.state[p]['x0'], torch.tensor([1., -2.], dtype=p.dtype))


@unittest.skipUnless(HAS_SCHEDULEFREE, 'optional schedulefree package is not installed')
class ScheduleFreeIntegrationTests(unittest.TestCase):
    def test_official_updates_match_explicit_sequences_for_all_rules(self):
        for name, factory in FACTORIES.items():
            for dtype in (torch.float32, torch.float64):
                with self.subTest(algorithm=name, dtype=dtype):
                    p = [torch.nn.Parameter(torch.tensor([[1., -2.], [3., 4.]], dtype=dtype).T),
                         torch.nn.Parameter(torch.tensor([.5], dtype=dtype))]
                    z = [torch.nn.Parameter(value.detach().clone()) for value in p]
                    x = [value.detach().clone() for value in p]
                    actual, expected = wrap(factory(p)), factory(z)
                    actual.train()
                    for step in range(1, 9):
                        for index, (a, b) in enumerate(zip(p, z)):
                            gradient = None if index == 1 and step % 2 else torch.full_like(a, .1 if step % 3 else 0.)
                            a.grad = gradient
                            b.grad = None if gradient is None else gradient.clone()
                        actual.step()
                        expected.step()
                        with torch.no_grad():
                            for average, value in zip(x, z):
                                average.lerp_(value, 1 / step)
                        for a, average, value in zip(p, x, z):
                            torch.testing.assert_close(a, average.lerp(value, .1))
                        actual.eval()
                        for a, average in zip(p, x):
                            torch.testing.assert_close(a, average)
                        actual.train()

    def test_eval_checkpoint_restores_exact_continuation(self):
        for name, factory in FACTORIES.items():
            with self.subTest(algorithm=name):
                p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
                actual = wrap(factory([p]), momentum=.7)
                actual.train()
                for _ in range(4):
                    p.grad = p.detach() * .05
                    actual.step()
                actual.eval()
                state = copy.deepcopy(actual.state_dict())
                q = torch.nn.Parameter(p.detach().clone())
                resumed = wrap(factory([q]), momentum=.7)
                resumed.load_state_dict(state)
                # The official convention is to save in eval mode and recreate
                # the wrapper with the same configuration before resuming.
                actual.train()
                resumed.train()
                for _ in range(4):
                    p.grad, q.grad = p.detach() * .05, q.detach() * .05
                    actual.step()
                    resumed.step()
                    torch.testing.assert_close(p, q, rtol=0, atol=0)
                actual.eval()
                resumed.eval()
                torch.testing.assert_close(p, q, rtol=0, atol=0)

    @unittest.skipUnless(hasattr(torch, 'compile'), 'torch.compile is unavailable')
    def test_compiled_base_matches_eager(self):
        from unittest.mock import patch
        compiler = torch.compile
        for name, factory in FACTORIES.items():
            with self.subTest(algorithm=name):
                torch._dynamo.reset()
                p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
                q = torch.nn.Parameter(p.detach().clone())
                with patch('torch.compile', side_effect=lambda fn, **kw: compiler(fn, backend='eager', **kw)):
                    actual = wrap(factory([p], compile=True))
                expected = wrap(factory([q]))
                actual.train()
                expected.train()
                for _ in range(4):
                    p.grad, q.grad = torch.full_like(p, .1), torch.full_like(q, .1)
                    actual.step()
                    expected.step()
                actual.eval()
                expected.eval()
                torch.testing.assert_close(p, q)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_matches_cpu(self):
        for name, factory in FACTORIES.items():
            with self.subTest(algorithm=name):
                p = torch.nn.Parameter(torch.tensor([1., -2.]))
                q = torch.nn.Parameter(p.detach().cuda())
                cpu, cuda = wrap(factory([p])), wrap(factory([q]))
                cpu.train()
                cuda.train()
                for _ in range(4):
                    p.grad, q.grad = torch.full_like(p, .1), torch.full_like(q, .1)
                    cpu.step()
                    cuda.step()
                cpu.eval()
                cuda.eval()
                torch.testing.assert_close(p, q.cpu())


if __name__ == '__main__':
    unittest.main()
