"""CUDA-graph-capturable Hybrid Muon (NS-5) + AdamW optimizer for heterogeneous 2-GPU DDP.

Features:
- Decoupled asymmetric ZeRO-1 NS-5 workload sharding (`muon_rank0_share`, default 0.78 on RTX 4090 /
  0.22 on RTX 3090) independent of data-parallel batch `rank0_share`.
- Flat BF16 communication buffer broadcast + strict/stream-ordered sync (`sync_muon_ortho`).
- Full CPU + CUDA compatibility (`HybridMuonNS5` runs cleanly on CPU/Gloo tests and CUDA/NCCL GPUs).
"""
from __future__ import annotations

from collections import defaultdict
import math
import torch

# Standard Keller Jordan / ApexLM NS-5 coefficients
NS5_COEFFS = (
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
)

# Stabilized Polar Express 5-stage polynomial (Amsel et al., Appendix A scaled by 1.01 safety factor)
_PE5_RAW = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
POLAR_EXPRESS_5_COEFFS = tuple(
    (a / 1.01, b / (1.01 ** 3), c / (1.01 ** 5)) for a, b, c in _PE5_RAW
)

# CANS 4-stage polynomial (eps=0.3 NanoGPT schedule, 12 matmuls vs 15 for NS-5)
CANS_4_COEFFS = (
    (8.420293602126344, -24.910491192120688, 18.472094206318726),
    (4.101228661246281, -3.0518555467946813, 0.5741241025302702),
    (3.6809819251109155, -2.75396502307162, 0.5401902781108926),
    (2.7280916801566666, -2.0315492757300913, 0.45866431681858805),
)

MUON_POLY_MAP = {
    'ns5': NS5_COEFFS,
    'polar_express_5': POLAR_EXPRESS_5_COEFFS,
    'cans_4': CANS_4_COEFFS,
}


class HybridMuonNS5:
    """Capturable Hybrid Muon (NS-5) + AdamW optimizer compatible with Alloy DDP workers."""

    _is_hybrid_muon = True

    def __init__(
        self,
        param_groups: list[dict],
        *,
        lr: torch.Tensor,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        muon_momentum: float = 0.95,
        muon_lr_mult: float = 2.0,
        muon_nesterov: bool = True,
        muon_wd: float | None = None,
        rank: int = 0,
        world_size: int = 1,
        rank0_share: float = 0.65,
        muon_rank0_share: float = 0.78,
        muon_poly: str = 'ns5',
        muon_fp32_norm: bool = False,
        allow_unsafe_poly: bool = False,
    ):
        if muon_poly not in MUON_POLY_MAP:
            raise ValueError(f'unsupported muon_poly {muon_poly!r}; expected one of {tuple(MUON_POLY_MAP)}')
        if muon_poly == 'cans_4' and not allow_unsafe_poly:
            raise ValueError(
                "muon_poly='cans_4' is quarantined due to BF16 polynomial blowup; "
                "use 'polar_express_5' or 'ns5', or pass allow_unsafe_poly=True for diagnostic tests"
            )
        if (
            not isinstance(lr, torch.Tensor)
            or lr.device.type not in ('cpu', 'cuda')
            or lr.dtype != torch.float32
            or lr.ndim != 0
        ):
            raise ValueError('HybridMuonNS5 requires scalar CPU or CUDA float32 lr Tensor')

        dev = lr.device
        is_cuda = dev.type == 'cuda'

        self.param_groups: list[dict] = []
        self.state: dict[torch.nn.Parameter, dict] = {}
        self.defaults = dict(lr=lr, betas=betas, eps=float(eps), capturable=is_cuda)
        self._lr_tensor = lr
        self.muon_momentum = float(muon_momentum)
        self.muon_lr_mult = float(muon_lr_mult)
        self.muon_nesterov = bool(muon_nesterov)
        self.muon_wd_override = float(muon_wd) if muon_wd is not None else None
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.rank0_share = float(rank0_share)
        self.muon_rank0_share = min(max(float(muon_rank0_share), 0.0), 1.0)
        self.muon_poly = str(muon_poly)
        self.muon_coeffs = MUON_POLY_MAP[self.muon_poly]
        self.muon_fp32_norm = bool(muon_fp32_norm or self.muon_poly == 'polar_express_5')
        self.muon_norm_safety = 1.01 if self.muon_poly == 'polar_express_5' else 1.0

        self._all_params: list[torch.nn.Parameter] = []
        self._all_grads: list[torch.Tensor] = []
        self._muon_grads: list[torch.Tensor] = []
        self._adam_grads: list[torch.Tensor] = []

        adam_groups: list[dict] = []
        muon_entries: list[dict] = []

        for g in param_groups:
            params = list(g['params'])
            if not params:
                continue
            wd = float(g.get('weight_decay', 0.0))
            lr_scale = float(g.get('lr_scale', 1.0))
            opt_kind = str(g.get('opt_kind', 'adamw'))
            split_chunks = int(g.get('split_chunks', 1))

            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                self._all_params.append(p)
                self._all_grads.append(p.grad)
                if opt_kind == 'muon':
                    self._muon_grads.append(p.grad)
                else:
                    self._adam_grads.append(p.grad)

            if opt_kind == 'muon':
                eff_wd = self.muon_wd_override if self.muon_wd_override is not None else wd
                self.param_groups.append(
                    {
                        'params': params,
                        'weight_decay': eff_wd,
                        'lr_scale': lr_scale,
                        'opt_kind': 'muon',
                        'split_chunks': split_chunks,
                        'lr': lr,
                    }
                )
                for p in params:
                    if p.ndim != 2 or p.shape[0] % split_chunks != 0:
                        raise ValueError(
                            f'Muon param must be 2D divisible by split_chunks={split_chunks}, got {tuple(p.shape)}'
                        )
                    buf = torch.zeros_like(p, dtype=torch.float32)
                    self.state[p] = {'muon_buf': buf}
                    m_sub = p.shape[0] // split_chunks
                    n_sub = p.shape[1]
                    muon_entries.append(
                        {
                            'param': p,
                            'grad': p.grad,
                            'buf': buf,
                            'wd': eff_wd,
                            'lr_scale': lr_scale,
                            'split_chunks': split_chunks,
                            'm_sub': m_sub,
                            'n_sub': n_sub,
                        }
                    )
            else:
                grp = {
                    'params': params,
                    'weight_decay': wd,
                    'lr_scale': lr_scale,
                    'opt_kind': 'adamw',
                    'lr': lr,
                    'betas': betas,
                    'eps': float(eps),
                    'capturable': is_cuda,
                }
                self.param_groups.append(grp)
                adam_groups.append(
                    {
                        'params': params,
                        'weight_decay': wd,
                        'lr_scale': lr_scale,
                    }
                )

        if adam_groups:
            self._adamw = torch.optim.AdamW(
                adam_groups,
                lr=lr,
                betas=betas,
                eps=float(eps),
                foreach=is_cuda,
                capturable=is_cuda,
            )
            for g in adam_groups:
                for p in g['params']:
                    st = {
                        'step': torch.zeros((), device=p.device, dtype=torch.float32),
                        'exp_avg': torch.zeros_like(p),
                        'exp_avg_sq': torch.zeros_like(p),
                    }
                    self._adamw.state[p] = st
                    self.state[p] = st
        else:
            self._adamw = None

        # Bucket Muon params by (m_sub, n_sub, wd, lr_scale) for batched 3D bmm NS-5.
        bucket_map: dict[tuple[int, int, float, float], list[dict]] = defaultdict(list)
        for ent in muon_entries:
            key = (ent['m_sub'], ent['n_sub'], ent['wd'], ent['lr_scale'])
            bucket_map[key].append(ent)

        self._muon_buckets: list[dict] = []
        for (m_sub, n_sub, wd, lr_scale), items in sorted(bucket_map.items()):
            rms_scale = 0.2 * math.sqrt(max(m_sub, n_sub))
            splits = [it['split_chunks'] for it in items]
            total_numel = sum(it['param'].numel() for it in items)
            ns_flops = sum(it['split_chunks'] * m_sub * n_sub * min(m_sub, n_sub) for it in items)
            self._muon_buckets.append(
                {
                    'm_sub': m_sub,
                    'n_sub': n_sub,
                    'wd': wd,
                    'lr_scale': lr_scale,
                    'rms_scale': rms_scale,
                    'transposed': m_sub > n_sub,
                    'params': [it['param'] for it in items],
                    'grads': [it['grad'] for it in items],
                    'bufs': [it['buf'] for it in items],
                    'splits': splits,
                    'b_tot': sum(splits),
                    'total_numel': total_numel,
                    'ns_flops': ns_flops,
                    'all_same_split': len(set(splits)) == 1,
                    'owner': 0,
                    'buf_start': 0,
                    'buf_end': total_numel,
                }
            )

        owner_loads = [0.0 for _ in range(self.world_size)]
        if self.world_size == 2:
            owner_targets = [self.muon_rank0_share, 1.0 - self.muon_rank0_share]
        else:
            owner_targets = [1.0 / max(self.world_size, 1)] * max(self.world_size, 1)
        owner_offsets = [0 for _ in range(self.world_size)]
        for b in sorted(self._muon_buckets, key=lambda x: x['ns_flops'], reverse=True):
            if self.world_size == 1:
                owner = 0
            elif self.world_size == 2 and owner_targets[1] <= 1e-6:
                owner = 0
            elif self.world_size == 2 and owner_targets[0] <= 1e-6:
                owner = 1
            else:
                owner = min(range(self.world_size), key=lambda r: owner_loads[r] / max(owner_targets[r], 1e-6))
            b['owner'] = owner
            owner_loads[owner] += b['ns_flops']
            start = owner_offsets[owner]
            end = start + b['total_numel']
            b['buf_start'] = start
            b['buf_end'] = end
            owner_offsets[owner] = end

        self._comm_buf: dict[int, torch.Tensor] = {
            r: torch.zeros(owner_offsets[r], device=dev, dtype=torch.bfloat16)
            for r in range(self.world_size)
            if owner_offsets[r] > 0
        }

    def zero_grad(self, set_to_none: bool = False) -> None:
        if set_to_none:
            raise ValueError('set_to_none=True is unsupported during CUDA graph capture')
        if self._all_grads:
            torch._foreach_zero_(self._all_grads)

    @torch.no_grad()
    def reset_state(self) -> None:
        if self._adamw is not None:
            for g in self._adamw.param_groups:
                for p in g['params']:
                    st = self._adamw.state[p]
                    st['step'].zero_()
                    st['exp_avg'].zero_()
                    st['exp_avg_sq'].zero_()
        for b in self._muon_buckets:
            torch._foreach_zero_(b['bufs'])
        for cb in self._comm_buf.values():
            cb.zero_()

    @torch.no_grad()
    def state_dict(self) -> dict:
        adam_state = []
        if self._adamw is not None:
            for g in self._adamw.param_groups:
                for p in g['params']:
                    st = self._adamw.state[p]
                    adam_state.append(
                        {
                            'step': st['step'].detach().cpu().clone(),
                            'exp_avg': st['exp_avg'].detach().cpu().clone(),
                            'exp_avg_sq': st['exp_avg_sq'].detach().cpu().clone(),
                        }
                    )
        muon_state = []
        for b in self._muon_buckets:
            muon_state.append([buf.detach().cpu().clone() for buf in b['bufs']])
        return {
            'schema': 'hybrid_muon_ns5_v1',
            'adam_state': adam_state,
            'muon_state': muon_state,
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict) -> None:
        if state.get('schema') != 'hybrid_muon_ns5_v1':
            raise ValueError(f"Unsupported HybridMuonNS5 state schema: {state.get('schema')!r}")
        if self._adamw is not None:
            idx = 0
            adam_state = state['adam_state']
            for g in self._adamw.param_groups:
                for p in g['params']:
                    src = adam_state[idx]
                    dst = self._adamw.state[p]
                    dst['step'].copy_(src['step'].to(dst['step'].device))
                    dst['exp_avg'].copy_(src['exp_avg'].to(dst['exp_avg'].device))
                    dst['exp_avg_sq'].copy_(src['exp_avg_sq'].to(dst['exp_avg_sq'].device))
                    idx += 1
            if idx != len(adam_state):
                raise ValueError(f'Adam state count mismatch: {idx} != {len(adam_state)}')
        muon_state = state['muon_state']
        if len(muon_state) != len(self._muon_buckets):
            raise ValueError(f'Muon bucket count mismatch: {len(muon_state)} != {len(self._muon_buckets)}')
        for b, src_list in zip(self._muon_buckets, muon_state):
            if len(src_list) != len(b['bufs']):
                raise ValueError('Muon bucket buffer length mismatch')
            for dst_buf, src_buf in zip(b['bufs'], src_list):
                dst_buf.copy_(src_buf.to(dst_buf.device))

    @torch.no_grad()
    def step_pre_comm(self, clip_scale: torch.Tensor | None = None) -> None:
        adam_multitensor = self._adamw is not None and bool(
            getattr(self._adamw, '_multitensor_fusion_installed', False)
        )
        if adam_multitensor:
            self._adamw.step(clip_scale=clip_scale)
            if clip_scale is not None and self._muon_grads:
                torch._foreach_mul_(self._muon_grads, clip_scale)
        else:
            if clip_scale is not None and self._all_grads:
                torch._foreach_mul_(self._all_grads, clip_scale)
            if self._adamw is not None:
                lr_base = float(self._lr_tensor.item())
                for g in self._adamw.param_groups:
                    g['lr'] = lr_base * float(g.get('lr_scale', 1.0))
                self._adamw.step()

        if not self._muon_buckets:
            return

        beta1 = self.muon_momentum
        for b in self._muon_buckets:
            grads = b['grads']
            bufs = b['bufs']
            m_sub = b['m_sub']
            n_sub = b['n_sub']

            torch._foreach_mul_(bufs, beta1)
            torch._foreach_add_(bufs, grads, alpha=1.0 - beta1)

            if b['owner'] != self.rank:
                continue

            if self.muon_nesterov:
                upds = torch._foreach_lerp(grads, bufs, beta1)
            else:
                upds = bufs

            if b['all_same_split'] and b['splits'][0] == 1:
                X = torch.stack(upds, dim=0)
            else:
                chunks = []
                for u, sp in zip(upds, b['splits']):
                    if sp == 1:
                        chunks.append(u.unsqueeze(0))
                    else:
                        chunks.append(u.view(sp, m_sub, n_sub))
                X = torch.cat(chunks, dim=0)

            if self.muon_fp32_norm:
                xf = X.float()
                if b['transposed']:
                    xf = xf.mT
                norm = xf.norm(dim=(-2, -1), keepdim=True).mul_(self.muon_norm_safety).add_(1e-7)
                X = (xf / norm).to(torch.bfloat16)
            else:
                X = X.to(torch.bfloat16)
                if b['transposed']:
                    X = X.mT

                norm = X.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7).to(torch.bfloat16)
                X = X / norm

            for a_c, b_c, c_c in self.muon_coeffs:
                A = torch.bmm(X, X.mT)
                B = b_c * A + c_c * torch.bmm(A, A)
                X = a_c * X + torch.bmm(B, X)

            is_capturing = (
                self._lr_tensor.device.type == 'cuda'
                and torch.cuda.is_current_stream_capturing()
            )
            if not is_capturing:
                if not bool(torch.isfinite(X).all()):
                    raise FloatingPointError(f'Non-finite Muon polar output in {self.muon_poly}')
                max_allowed_norm = 4.0 * math.sqrt(min(m_sub, n_sub))
                actual_max_norm = float(X.float().norm(dim=(-2, -1)).max().item())
                if actual_max_norm > max_allowed_norm:
                    raise FloatingPointError(
                        f'Muon {self.muon_poly} output norm {actual_max_norm:.4g} exceeds safety bound {max_allowed_norm:.4g}'
                    )

            if b['transposed']:
                X = X.mT
            self._comm_buf[b['owner']][b['buf_start'] : b['buf_end']].copy_(X.reshape(-1))

    @torch.no_grad()
    def sync_muon_ortho(
        self,
        dist,
        *,
        compute_stream: torch.cuda.Stream | None = None,
        strict_sync: bool = False,
    ) -> None:
        if self.world_size <= 1 or not self._comm_buf:
            return
        if self._lr_tensor.device.type != 'cuda':
            works = [dist.broadcast(cb, src=owner, async_op=True) for owner, cb in self._comm_buf.items()]
            for w in works:
                w.wait()
            return
        if strict_sync or compute_stream is None:
            torch.cuda.synchronize()
            works = [dist.broadcast(cb, src=owner, async_op=True) for owner, cb in self._comm_buf.items()]
            for w in works:
                w.wait()
            torch.cuda.synchronize()
            return

        cur = torch.cuda.current_stream()
        cur.wait_stream(compute_stream)
        works = [dist.broadcast(cb, src=owner, async_op=True) for owner, cb in self._comm_buf.items()]
        for w in works:
            w.wait()
        compute_stream.wait_stream(cur)

    @torch.no_grad()
    def step_post_comm(self) -> None:
        if not self._muon_buckets:
            return
        lr_base = self._lr_tensor * self.muon_lr_mult
        for b in self._muon_buckets:
            params = b['params']
            m_sub = b['m_sub']
            n_sub = b['n_sub']
            lr_eff = lr_base * b['lr_scale']
            alpha_t = -lr_eff * b['rms_scale']
            X = (
                self._comm_buf[b['owner']][b['buf_start'] : b['buf_end']]
                .view(b['b_tot'], m_sub, n_sub)
                .float()
                * alpha_t
            )

            ortho_list: list[torch.Tensor] = []
            offset = 0
            for sp in b['splits']:
                if sp == 1:
                    ortho_list.append(X[offset])
                else:
                    ortho_list.append(X[offset : offset + sp].reshape(sp * m_sub, n_sub))
                offset += sp

            if b['wd'] > 0.0:
                decay_factor = 1.0 - lr_eff * b['wd']
                torch._foreach_mul_(params, decay_factor)
            torch._foreach_add_(params, ortho_list)

    @torch.no_grad()
    def step(self, clip_scale: torch.Tensor | None = None) -> None:
        if self.world_size > 1:
            raise RuntimeError(
                'HybridMuonNS5.step() omits distributed broadcast; when world_size > 1 call '
                'step_pre_comm(), sync_muon_ortho(dist), step_post_comm()'
            )
        self.step_pre_comm(clip_scale=clip_scale)
        self.step_post_comm()
