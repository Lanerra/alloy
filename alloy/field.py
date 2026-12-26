"""Supported field execution: CPU reference, CUDA prefetch, CUDA no-tape.

Both CUDA implementations retain the original FP32 arithmetic, disable FMA,
and widen address products to int64. Selection observes the caller's grad mode
before entering a custom autograd function. Model train/eval mode is irrelevant.
"""
import torch
from torch.nn import functional as F


def _cpu_reference(key, query, value, gate, tau):
    inputs = key, query, value, gate, tau
    if any(not isinstance(x, torch.Tensor) for x in inputs):
        raise TypeError('all field inputs must be tensors')
    if key.ndim != 4 or value.ndim != 4:
        raise ValueError('key/query/value require rank four')
    b, h, t, m = key.shape
    d = value.shape[-1]
    if query.shape != key.shape or value.shape[:3] != (b, h, t) or gate.shape != (b, h, t) or tau.shape != (h, m - 1):
        raise ValueError('inconsistent field shapes')
    if b < 1 or h < 1 or not 2 <= m <= 64 or not 1 <= d <= 128:
        raise ValueError('unsupported field geometry')
    if any(x.dtype != torch.float32 or x.device.type != 'cpu' for x in inputs):
        raise ValueError('CPU field inputs must all be FP32 CPU tensors')
    state = key.new_zeros(b, h, m, d)
    reads = []
    for tick in range(t):
        detail = state[:, :, 1:]
        visible = torch.cat((state[:, :, :1], detail.sign() * F.relu(detail.abs() - tau[None, :, :, None])), -2)
        reads.append((query[:, :, tick, :, None] * visible).sum(-2))
        k = key[:, :, tick]
        error = value[:, :, tick] - (k[..., None] * state).sum(-2)
        norm = k.square().sum(-1).clamp_min(torch.finfo(state.dtype).tiny)
        state = state + gate[:, :, tick, None, None] * k[..., None] * error[:, :, None, :] / norm[..., None, None]
    return torch.stack(reads, 2) if t else value[:, :, :0]


def _cpu_gated_reference(key, query, value, gate, decay, tau):
    """CPU FP32 reference for the gated UT/WY read-before-write delta field."""
    inputs = key, query, value, gate, decay, tau
    if any(not isinstance(x, torch.Tensor) for x in inputs):
        raise TypeError('all gated field inputs must be tensors')
    if key.ndim != 4 or value.ndim != 4:
        raise ValueError('key/query/value require rank four')
    b, h, t, m = key.shape
    d = value.shape[-1]
    if (query.shape != key.shape or value.shape[:3] != (b, h, t)
            or gate.shape != (b, h, t) or decay.shape != (b, h, t)
            or tau.shape != (h, m - 1)):
        raise ValueError('inconsistent gated field shapes')
    if b < 1 or h < 1 or not 2 <= m <= 64 or not 1 <= d <= 128:
        raise ValueError('unsupported gated field geometry')
    if any(x.dtype != torch.float32 or x.device.type != 'cpu' for x in inputs):
        raise ValueError('CPU gated field inputs must all be FP32 CPU tensors')
    eps = 1.1754943508222875e-38
    state = key.new_zeros(b, h, m, d)
    reads = []
    for tick in range(t):
        detail = state[:, :, 1:]
        visible = torch.cat((state[:, :, :1], detail.sign() * F.relu(detail.abs() - tau[None, :, :, None])), -2)
        reads.append((query[:, :, tick, :, None] * visible).sum(-2))
        k = key[:, :, tick]
        gam = decay[:, :, tick, None, None]
        s_decayed = gam * state
        error = value[:, :, tick] - (k[..., None] * s_decayed).sum(-2)
        raw_norm = k.square().sum(-1)
        norm = raw_norm.clamp_min(eps)
        alpha = torch.where(raw_norm >= eps, gate[:, :, tick] / norm, torch.zeros_like(gate[:, :, tick]))
        state = s_decayed + alpha[..., None, None] * k[..., None] * error[:, :, None, :]
    return torch.stack(reads, 2) if t else value[:, :, :0]


class _CPUWriteKey(torch.autograd.Function):
    """Guarded g*k/(k·k) with a joint derivative for tiny active keys."""

    @staticmethod
    def forward(ctx, key, gate):
        eps = torch.finfo(key.dtype).tiny
        norm = key.square().sum(-1)
        active = norm >= eps
        ctx.save_for_backward(key, gate, active)
        alpha = torch.where(active, gate / norm.clamp_min(eps), 0.)
        return alpha[..., None] * key

    @staticmethod
    def backward(ctx, grad):
        key, gate, active = ctx.saved_tensors
        # Differentiating g/n separately can overflow FP32 before multiplying
        # by 2*k. Contract the full Jacobian in FP64, then narrow the result.
        k = key.double()
        n = torch.where(active, k.square().sum(-1), 1.)
        u = torch.where(active[..., None], grad.double(), 0.)
        dg = (u * k).sum(-1) / n
        dk = (gate.double() / n)[..., None] * (u - 2 * k * dg[..., None])
        return dk.float(), dg.float()


def _cpu_gated_notau_stateful(key, query, value, gate, decay, initial_state=None):
    """CPU FP32 reference for the no-tau gated UT/WY delta field returning (reads, final_state)."""
    inputs = key, query, value, gate, decay
    if any(not isinstance(x, torch.Tensor) for x in inputs):
        raise TypeError('all gated field inputs must be tensors')
    if key.ndim != 4 or value.ndim != 4:
        raise ValueError('key/query/value require rank four')
    b, h, t, m = key.shape
    d = value.shape[-1]
    if (query.shape != key.shape or value.shape[:3] != (b, h, t)
            or gate.shape != (b, h, t) or decay.shape != (b, h, t)):
        raise ValueError('inconsistent gated field shapes')
    if b < 1 or h < 1 or not 2 <= m <= 64 or not 1 <= d <= 128:
        raise ValueError('unsupported gated field geometry')
    if any(x.dtype != torch.float32 or x.device.type != 'cpu' for x in inputs):
        raise ValueError('CPU gated field inputs must all be FP32 CPU tensors')
    if initial_state is not None:
        if (not isinstance(initial_state, torch.Tensor)
                or initial_state.shape != (b, h, m, d)
                or initial_state.dtype != torch.float32
                or initial_state.device.type != 'cpu'):
            raise ValueError('invalid initial_state')
        state = initial_state.clone()
    else:
        state = key.new_zeros(b, h, m, d)
    if t == 0:
        return value[:, :, :0].clone(), state
    reads = []
    for tick in range(t):
        reads.append((query[:, :, tick, :, None] * state).sum(-2))
        k = key[:, :, tick]
        gam = decay[:, :, tick, None, None]
        s_decayed = gam * state
        error = value[:, :, tick] - (k[..., None] * s_decayed).sum(-2)
        write_key = _CPUWriteKey.apply(k, gate[:, :, tick])
        state = s_decayed + write_key[..., None] * error[:, :, None, :]
    return torch.stack(reads, 2), state


def _cpu_gated_notau_reference(key, query, value, gate, decay):
    """CPU FP32 reference for the no-tau gated UT/WY read-before-write delta field."""
    return _cpu_gated_notau_stateful(key, query, value, gate, decay)[0]


def _cuda_training_read(key, query, value, gate, tau):
    from ._kernels.arithmetic import fused_delta_read
    return fused_delta_read(key, query, value, gate, tau)


def _cuda_inference_read(key, query, value, gate, tau):
    from ._kernels.stateful import fused_delta_stateful
    return fused_delta_stateful(key, query, value, gate, tau, block_d=64, num_warps=4)[0]


def delta_read(key, query, value, gate, tau):
    """Default field operator; choose no-tape only when no backward is needed."""
    if key.device.type == 'cpu':
        return _cpu_reference(key, query, value, gate, tau)
    if key.device.type != 'cuda':
        raise ValueError('only CPU and CUDA field execution are supported')
    inputs = key, query, value, gate, tau
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        return _cuda_training_read(*inputs)
    return _cuda_inference_read(*inputs)


def gated_delta_read(key, query, value, gate, decay, tau):
    """Gated delta field dispatch across CPU FP32 reference and CUDA UT/WY kernels."""
    if key.device.type == 'cpu':
        return _cpu_gated_reference(key, query, value, gate, decay, tau)
    if key.device.type != 'cuda':
        raise ValueError('only CPU and CUDA gated field execution are supported')
    inputs = key, query, value, gate, decay, tau
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        from ._kernels.gated_recompute_chunked import fused_gated_delta_read
        return fused_gated_delta_read(*inputs)
    from ._kernels.gated_recompute_chunked import fused_gated_delta_stateful
    return fused_gated_delta_stateful(*inputs)[0]


_DEVICE_NOTAU_CHUNK_SIZE: dict[int, int] = {}


def _default_notau_chunk_size(device: torch.device) -> int:
    if device.type != 'cuda':
        return 32
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _DEVICE_NOTAU_CHUNK_SIZE.get(idx)
    if cached is None:
        major, minor = torch.cuda.get_device_capability(idx)
        # SM86 (RTX 3090, 6 MiB L2) is ~5-10% faster at C=16; SM89 (RTX 4090, 48 MiB L2) is optimal at C=32.
        cached = 16 if (major, minor) == (8, 6) else 32
        _DEVICE_NOTAU_CHUNK_SIZE[idx] = cached
    return cached


def gated_delta_notau_read(key, query, value, gate, decay, *, chunk_size=None):
    """No-tau gated delta field dispatch across CPU FP32 reference and CUDA chunkwise-matmul UT/WY kernels."""
    if key.device.type == 'cpu':
        return _cpu_gated_notau_reference(key, query, value, gate, decay)
    if key.device.type != 'cuda':
        raise ValueError('only CPU and CUDA gated field execution are supported')
    if chunk_size is None:
        chunk_size = _default_notau_chunk_size(key.device)
    inputs = key, query, value, gate, decay
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        from ._kernels.gated_notau_chunked import fused_gated_delta_notau_read
        return fused_gated_delta_notau_read(*inputs, chunk_size=chunk_size)
    from ._kernels.gated_notau_chunked import fused_gated_delta_notau_stateful
    return fused_gated_delta_notau_stateful(*inputs, chunk_size=chunk_size)[0]


def gated_delta_notau_logit_read(key, query, value, gate_logit, decay, *,
                                 gate_scale=1.0, chunk_size=None, recompute_mode='none'):
    """Gram-free ReWY gated delta dispatch taking pre-sigmoid gate_logit on CPU or CUDA."""
    if key.device.type == 'cpu':
        scale = gate_scale[None, :, None].to(gate_logit) if isinstance(gate_scale, torch.Tensor) else float(gate_scale)
        return _cpu_gated_notau_reference(key, query, value, scale * torch.sigmoid(gate_logit), decay)
    if key.device.type != 'cuda':
        raise ValueError('only CPU and CUDA gated field execution are supported')
    if chunk_size is None:
        chunk_size = _default_notau_chunk_size(key.device)
    inputs = key, query, value, gate_logit, decay
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        from ._kernels.gated_notau_chunked import fused_gated_delta_notau_logit_read
        return fused_gated_delta_notau_logit_read(
            *inputs, gate_scale=gate_scale, chunk_size=chunk_size, recompute_mode=recompute_mode,
        )
    from ._kernels.gated_notau_chunked import fused_gated_delta_notau_logit_stateful
    return fused_gated_delta_notau_logit_stateful(*inputs, gate_scale=gate_scale, chunk_size=chunk_size)[0]


def gated_delta_notau_stateful(key, query, value, gate, decay, *, initial_state=None, chunk_size=None):
    """Inference-only no-tau gated delta field returning (reads, final_state)."""
    inputs = (key, query, value, gate, decay)
    if torch.is_grad_enabled() and (
        any(x.requires_grad for x in inputs if isinstance(x, torch.Tensor))
        or (isinstance(initial_state, torch.Tensor) and initial_state.requires_grad)
    ):
        raise RuntimeError('gated_delta_notau_stateful is inference-only; use torch.inference_mode() or torch.no_grad()')
    with torch.no_grad():
        if key.device.type == 'cpu':
            return _cpu_gated_notau_stateful(key, query, value, gate, decay, initial_state=initial_state)
        if key.device.type != 'cuda':
            raise ValueError('only CPU and CUDA gated field execution are supported')
        if chunk_size is None:
            chunk_size = _default_notau_chunk_size(key.device)
        from ._kernels.gated_notau_chunked import fused_gated_delta_notau_stateful
        return fused_gated_delta_notau_stateful(
            key, query, value, gate, decay, initial_state=initial_state, chunk_size=chunk_size,
        )


def gated_delta_notau_step(key, query, value, gate, decay, state):
    """Single-tick (T=1) exact FP32 no-tau gated delta step on CPU or CUDA."""
    inputs = (key, query, value, gate, decay, state)
    if any(not isinstance(x, torch.Tensor) for x in inputs):
        raise TypeError('all gated field step inputs must be tensors')
    if key.ndim != 3 or query.shape != key.shape or value.ndim != 3 or gate.ndim != 2 or decay.ndim != 2 or state.ndim != 4:
        raise ValueError('expected K/Q[B,H,M], V[B,H,D], gate/decay[B,H], state[B,H,M,D]')
    b, h, m = key.shape
    d = value.shape[-1]
    if value.shape[:2] != (b, h) or gate.shape != (b, h) or decay.shape != (b, h) or state.shape != (b, h, m, d):
        raise ValueError('inconsistent gated field step shapes')
    if any(x.dtype != torch.float32 or x.device != key.device for x in inputs):
        raise ValueError('all gated field step inputs must be FP32 on the same device')
    if key.device.type not in ('cpu', 'cuda'):
        raise ValueError('only CPU and CUDA gated field execution are supported')
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        raise RuntimeError('gated_delta_notau_step is inference-only; use torch.inference_mode() or torch.no_grad()')
    with torch.no_grad(), torch.autocast(device_type=key.device.type, enabled=False):
        read = torch.matmul(query.unsqueeze(-2), state).squeeze(-2)
        s_dec = decay[..., None, None] * state
        k_s = torch.matmul(key.unsqueeze(-2), s_dec).squeeze(-2)
        err = value - k_s
        raw_norm = key.square().sum(dim=-1)
        norm = raw_norm.clamp_min(1.1754943508222875e-38)
        alpha_raw = torch.where(raw_norm >= 1.1754943508222875e-38, gate / norm, torch.zeros_like(gate))
        alpha = alpha_raw[..., None, None]
        new_state = s_dec + alpha * key.unsqueeze(-1) * err.unsqueeze(-2)
    return read, new_state
