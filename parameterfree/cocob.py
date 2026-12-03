# Copyright (c) 2023, 2024, 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

import math

import torch
from torch.optim.optimizer import Optimizer

class COCOB(Optimizer):
    r"""Implements the COCOB algorithm.
    It has been proposed in `Training Deep Networks without Learning Rates Through Coin Betting`_.
    
    Args:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        alpha (float, optional): It was proposed to increase the stability in the first iterations,
            similarly and independently to the learning rate warm-up. The number roughly denotes the
            number of rounds of warm-up (default 100)
        eps (float, optional): term added to the denominator to improve
            numerical stability (default: 1e-8)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
        compile (bool, optional): fuse tensor updates with torch.compile (default: False)
        error_if_nonfinite (bool, optional): validate gradients and candidate state
            before committing an update (default: True). On CUDA this synchronizes
            once per step; disable to omit these checks.
        foreach (bool, optional): use multi-tensor operations. Default None selects
            them on CUDA for parameters of one dtype/device. True forces this
            path, False keeps per-tensor operations. Checkpoints are unchanged.
    .. _Training Deep Networks without Learning Rates Through Coin Betting:
        https://arxiv.org/abs/1705.07795
    """

    def __init__(self, params, alpha: float = 100, eps: float = 1e-8, weight_decay: float = 0,
                 error_if_nonfinite: bool = True, compile: bool = False, foreach=None):
        if not math.isfinite(eps) or eps < 0:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("Invalid alpha value: {}".format(alpha))
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError(
                "Invalid weight_decay value: {}".format(weight_decay))

        defaults = dict(weight_decay=weight_decay, lr=1.0)
        self._alpha = alpha
        self._eps = eps
        self.error_if_nonfinite = error_if_nonfinite
        self._compile = compile
        self._update = self._functional_step
        if compile:
            if not hasattr(torch, 'compile'):
                raise ValueError('compile=True requires torch.compile support')
            self._update = torch.compile(self._update, fullgraph=True)

        super(COCOB, self).__init__(params, defaults)
        if foreach is not None and not isinstance(foreach, bool):
            raise ValueError('foreach must be True, False, or None')
        self.foreach = foreach
        parameters = [p for group in self.param_groups for p in group['params']]
        homogeneous = len({(p.device, p.dtype) for p in parameters}) == 1
        if foreach and not homogeneous:
            raise ValueError('COCOB foreach=True requires one parameter dtype and device')
        available = all(hasattr(torch, name) for name in (
            '_foreach_abs', '_foreach_maximum', '_foreach_addcmul', '_foreach_copy_'))
        if foreach and not available:
            raise ValueError('foreach=True requires PyTorch tensor-list operators')
        self._foreach = (homogeneous and available and all(p.is_cuda for p in parameters)) if foreach is None else foreach

    def add_param_group(self, param_group):
        for name in ('lr', 'weight_decay'):
            value = param_group.get(name, self.defaults[name])
            if not math.isfinite(value) or value < 0:
                raise ValueError('Invalid {} value: {}'.format(name, value))
        super().add_param_group(param_group)

    def state_dict(self):
        state = super().state_dict()
        state['cocob'] = dict(alpha=self._alpha, eps=self._eps)
        return state

    def load_state_dict(self, state_dict):
        config = state_dict.get('cocob')
        if config is None:
            raise ValueError('Missing COCOB configuration; older checkpoints are unsupported')
        alpha, eps = config['alpha'], config['eps']
        if not math.isfinite(alpha) or alpha < 0 or not math.isfinite(eps) or eps < 0:
            raise ValueError('Invalid COCOB checkpoint configuration')
        super().load_state_dict(state_dict)
        self._alpha, self._eps = alpha, eps

    def _use_scaled_denominator(self, dtype):
        # alpha >= 2 makes (N + L) / alpha representable whenever N and L
        # are finite. Keep alpha's reciprocal and L / alpha normal as well.
        limits = torch.finfo(dtype)
        return 2 <= self._alpha <= 1 / limits.tiny and self._eps / self._alpha >= limits.tiny

    @torch.no_grad()
    def step(self, closure = None):
        """Performs a single optimization step.
        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        points, gradients, states, initializations = [], [], [], []
        
        for group in self.param_groups:
            lr = group['lr']
            decay = group['weight_decay']
            if not math.isfinite(lr) or lr < 0 or not math.isfinite(decay) or decay < 0:
                raise ValueError('lr and weight_decay must be finite and nonnegative')
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('COCOB does not support sparse gradients')

                state = self.state.get(p, {})

                # State initialization
                # Wrappers may already have stored their own buffers here.
                if 'sum_negative_gradients' not in state:
                    # Stage initialization: a checked rejection must leave even
                    # a first-step checkpoint (and wrapper-owned state) intact.
                    state = dict(state)
                    # Sum of the negative gradients
                    state['sum_negative_gradients'] = torch.zeros_like(p).detach()
                    # Sum of the absolute values of the stochastic subgradients
                    state['grad_norm_sum'] = torch.zeros_like(p).detach()
                    # Maximum observed scale
                    state['L'] = torch.full_like(p, self._eps)
                    # Reward/wealth of the algorithm for each coordinate
                    state['reward'] = torch.zeros_like(p).detach()
                    # We need to save the initial point because this is a FTRL-based algorithm
                    state['x0'] = torch.clone(p.data).detach()
                    initializations.append((p, state))

                if group['weight_decay'] != 0:
                    grad = grad.add(p, alpha=group['weight_decay'])
                    
                if lr != 1.0:
                    grad = grad * lr

                points.append(p)
                gradients.append(grad)
                states.append(state)

        if not points:
            return loss
        candidates, predictions, valid = self._update(points, gradients, states)
        if valid is not None:
            if not bool(valid):
                raise RuntimeError('COCOB received non-finite gradients or invalid state')
            for point, prediction in zip(points, predictions):
                point.copy_(prediction)
        for state, candidate in zip(states, candidates):
            state.update(candidate)
        for point, state in initializations:
            self.state[point].update(state)
        return loss

    def _functional_step(self, points, gradients, states):
        if self._foreach:
            return self._foreach_step(points, gradients, states)
        # Compile all active tensors together, leaving closures and lazy state
        # initialization outside the graph. Preserve the existing checkpoint keys.
        candidates, predictions = [], []
        valid = None
        for point, gradient, state in zip(points, gradients, states):
            abs_grad = gradient.abs()
            scale = torch.maximum(state['L'], abs_grad)
            negative_sum = state['sum_negative_gradients'] - gradient
            norm_sum = state['grad_norm_sum'] + abs_grad
            reward = torch.addcmul(state['reward'], gradient,
                                   point - state['x0'], value=-1).clamp_min(0)
            if self._use_scaled_denominator(scale.dtype):
                # (R/L + 1) * (S / max((N+L)/alpha, L)) / alpha.
                # Scaling both addends first avoids overflow. Only two tensor
                # divisions remain; 1/alpha is a shared Python constant. Unlike
                # 1/L, its reciprocal cannot underflow for very large gradients.
                inverse_alpha = 1 / self._alpha
                denominator = torch.maximum(norm_sum * inverse_alpha + scale * inverse_alpha, scale)
                prediction = ((reward / scale + 1) *
                              ((negative_sum / denominator) * inverse_alpha) + state['x0'])
            else:
                # Normalize before multiplying: forming scale**2 or alpha*scale
                # can underflow/overflow although the normalized update is finite.
                # A never-observed coordinate with eps=0 has zero reward and sum.
                safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
                denominator = torch.maximum(norm_sum / safe_scale + 1,
                                             torch.ones_like(scale) * self._alpha)
                prediction = ((reward / safe_scale + 1) *
                              ((negative_sum / safe_scale) / denominator) + state['x0'])
            candidate = dict(sum_negative_gradients=negative_sum,
                             grad_norm_sum=norm_sum, L=scale, reward=reward,
                             x0=state['x0'])
            if self.error_if_nonfinite:
                check = torch.isfinite(gradient).all() & torch.isfinite(prediction).all()
                for value in candidate.values():
                    check = check & torch.isfinite(value).all()
                valid = check if valid is None else valid & check
                predictions.append(prediction)
                candidates.append(candidate)
            else:
                # Keep state storage stable and fuse writes with the update.
                # No model-sized candidates escape the unchecked compiled graph.
                for key in ('sum_negative_gradients', 'grad_norm_sum', 'L', 'reward'):
                    state[key].copy_(candidate[key])
                point.copy_(prediction)
        return candidates, predictions, valid

    def _foreach_step(self, points, gradients, states):
        anchors = [state['x0'] for state in states]
        absolute_gradients = torch._foreach_abs(gradients)
        scales = torch._foreach_maximum([state['L'] for state in states], absolute_gradients)
        negative_sums = torch._foreach_sub([state['sum_negative_gradients'] for state in states], gradients)
        norm_sums = torch._foreach_add([state['grad_norm_sum'] for state in states], absolute_gradients)
        rewards = torch._foreach_addcmul([state['reward'] for state in states], gradients,
                                        torch._foreach_sub(points, anchors), value=-1)
        rewards = torch._foreach_maximum(rewards, 0)
        if all(self._use_scaled_denominator(scale.dtype) for scale in scales):
            inverse_alpha = 1 / self._alpha
            denominators = torch._foreach_maximum(torch._foreach_add(
                torch._foreach_mul(norm_sums, inverse_alpha),
                torch._foreach_mul(scales, inverse_alpha)), scales)
            predictions = torch._foreach_add(torch._foreach_mul(
                torch._foreach_add(torch._foreach_div(rewards, scales), 1),
                torch._foreach_mul(torch._foreach_div(negative_sums, denominators), inverse_alpha)), anchors)
        else:
            safe_scales = [torch.where(scale > 0, scale, torch.ones_like(scale)) for scale in scales]
            denominators = torch._foreach_maximum(
                torch._foreach_add(torch._foreach_div(norm_sums, safe_scales), 1),
                torch._foreach_mul([torch.ones_like(scale) for scale in scales], self._alpha))
            predictions = torch._foreach_add(torch._foreach_mul(
                torch._foreach_add(torch._foreach_div(rewards, safe_scales), 1),
                torch._foreach_div(torch._foreach_div(negative_sums, safe_scales), denominators)), anchors)
        candidates = [dict(sum_negative_gradients=negative_sum, grad_norm_sum=norm_sum,
                           L=scale, reward=reward, x0=anchor)
                      for negative_sum, norm_sum, scale, reward, anchor in
                      zip(negative_sums, norm_sums, scales, rewards, anchors)]
        valid = None
        if self.error_if_nonfinite:
            for gradient, prediction, candidate in zip(gradients, predictions, candidates):
                check = torch.isfinite(gradient).all() & torch.isfinite(prediction).all()
                for value in candidate.values():
                    check = check & torch.isfinite(value).all()
                valid = check if valid is None else valid & check
            return candidates, predictions, valid
        destinations, sources = list(points), list(predictions)
        for key in ('sum_negative_gradients', 'grad_norm_sum', 'L', 'reward'):
            destinations.extend(state[key] for state in states)
            sources.extend(candidate[key] for candidate in candidates)
        torch._foreach_copy_(destinations, sources)
        return [], [], None
