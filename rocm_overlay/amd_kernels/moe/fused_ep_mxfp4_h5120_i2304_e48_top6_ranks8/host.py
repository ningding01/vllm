# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Expert-parallel host: the per-rank pool and control words mapped on every peer, the token-count dispatch and the
launch of the fused kernel (``kernel.compile_fused``)."""
import ctypes
import functools
import logging
from dataclasses import dataclass

import torch
import torch.distributed as dist

from amd_kernels.common import hip_runtime as ops
from amd_kernels.common.tensor_shim import _run_compiled

from .kernel import (CTL_BYTES, E, H, I, NE_MAX, READY_STRIDE, TM, TOPK, compile_fused, max_blocks, pool_layout)

MAX_TOKENS = TM
ND = 128  # dispatch workgroups per rank
# upper token bound -> (bm, GEMM1 K-waves, GEMM1 prefetch, GEMM1 16-column pairs per wave, GEMM1 ring stages,
# GEMM2 columns, GEMM2 prefetch, GEMM2 ring stages, cached weights for an expert with several blocks, waves per
# workgroup, persistent workgroups); tiles as moe/mxfp4_h5120_i2304_e48_top6 (its benchmark sweeps)
DISPATCH = (
    (2, (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 256)),
    (8, (16, 4, 3, 4, 0, 256, 4, 0, False, 4, 256)),
    (48, (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 512)),
    (160, (32, 1, 3, 4, 3, 256, 4, 3, True, 4, 256)),
    (448, (64, 1, 2, 2, 4, 256, 3, 6, True, 8, 256)),
    (MAX_TOKENS, (128, 1, 2, 2, 3, 256, 3, 3, True, 8, 256)),
)


def sized_tokens(m: int, rows_hint=None) -> int:
    """The token count the tiles are sized for: twice ``m`` up to 448 (the rank that owns hot experts receives more
    rows than its tokens' share), at least ``rows_hint``. Measured on 8 ranks (uniform / zipf / one rank's experts only):
    from 9 tokens the 32-row tier (bm 32, 160) is no slower than the 16-row one when routing is uniform and 25 % faster
    when it is not (T 16 hot 155 us against 206); from 49 tokens the 8-wave 64-row tier costs 3 % uniform and saves 6 %
    (zipf) and 25 % (hot)."""
    s = max(m, min(2 * m, DISPATCH[-2][0]), min(rows_hint or 0, MAX_TOKENS), 1)
    if m > 8:
        s = max(s, DISPATCH[3][0])
    if m > 48:
        s = max(s, DISPATCH[3][0] + 1)
    return s


logger = logging.getLogger(__name__)

# up to this many tokens per rank the shared expert runs while the peers' rows arrive ("early"), above it as the last
# expert of the block table ("table"): 8 ranks, uniform routing, us added per call (early / table): T 16 8.5 / -,
# T 64 10.1 / 17.4, T 96 21.3 / -, T 128 23.0 / 11.6, T 384 41.6 / 22.0
SHARED_EARLY_MAX = 64


def shared_mode(m: int, rows_hint=None) -> str:
    """The shared expert's schedule of a call, from the same row count as its tile tier (``rows_hint``, the DP-group
    maximum, when given), so the warm-up can enumerate every (tier, mode) a call can take."""
    return "early" if max(m, rows_hint or 0) <= SHARED_EARLY_MAX else "table"


def variant_of(m: int, rows_hint, shared: bool) -> tuple:
    """The compiled variant a call of ``m`` tokens with ``rows_hint`` runs (besides MXFP8 / bf16 rows): its tile tier
    and, with the shared expert, its schedule."""
    return config_for(sized_tokens(m, rows_hint)), (shared_mode(m, rows_hint) if shared else None)


@functools.cache
def _variant_inputs(shared: bool) -> dict:
    """Every variant a call can take -> one (m, rows_hint) reaching it: m from 0 to MAX_TOKENS, rows_hint None or
    from m to MAX_TOKENS (the DP-group maximum is at least the rank's own count)."""
    reach: dict = {}
    for m in range(MAX_TOKENS + 1):
        for r in [None, *range(m, MAX_TOKENS + 1)]:
            reach.setdefault(variant_of(m, r, shared), (m, r))
    return reach


def config_for(n_tokens: int):
    return next(cfg for bound, cfg in DISPATCH if n_tokens <= bound)


@dataclass
class ExpertWeights:
    """One layer's local experts (48, or ``epr`` <= 63 with redundant experts) in the kernel layouts (a pure
    permutation of the checkpoint bytes)."""

    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor

    @classmethod
    def from_row_major(cls, w13, w13_scale, w2, w2_scale) -> "ExpertWeights":
        """From the checkpoint layouts of ``reference`` (uint8 views of the packed FP4 and e8m0 tensors); once, before
        graph capture. Same bytes as AITER's ``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4``."""
        from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

        n = w13.shape[0]
        assert n <= NE_MAX and w13.shape[1:] == (2 * I, H // 2) and w2.shape[1:] == (H, I // 2)
        u8 = torch.uint8
        return cls(
            shuffle_weight_a16w4(w13.view(u8), 16, True).view(u8).contiguous(),
            shuffle_scale_a16w4(w13_scale.view(u8).reshape(-1, H // 32), n, True).view(u8).contiguous(),
            shuffle_weight_a16w4(w2.view(u8), 16, False).view(u8).contiguous(),
            shuffle_scale_a16w4(w2_scale.view(u8).reshape(-1, I // 32), n, False).view(u8).contiguous(),
        )


@dataclass
class SharedWeights:
    """One layer's shared expert in FP8 for the fused launch (``ExpertParallel(shared=True)``): e4m3 weights in AITER's
    (16, 16) preshuffle (the layout the MXFP8 linears serve from, which is the FP8 operand layout of the scaled MFMA:
    per 16 rows and 128-K step, lane ``16 q + n`` reads K ``[16 q, 16 q + 16)`` and ``64 + ..`` of row ``n``) and
    e8m0 scales per 32 K in AITER's scale shuffle (a small copy, once, before graph capture)."""

    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor

    @classmethod
    def from_row_major(cls, w13, w13_scale, w2, w2_scale) -> "SharedWeights":
        """``w13`` e4m3 ``[2 * 2304, 5120]`` (gate rows, then up rows) with e8m0 ``[4608, 160]``, ``w2`` e4m3
        ``[5120, 2304]`` with e8m0 ``[5120, 72]`` (uint8 views accepted)."""
        from aiter.ops.shuffle import shuffle_scale_a16w4

        u8 = torch.uint8
        assert w13.shape == (2 * I, H) and w2.shape == (H, I)
        assert w13_scale.shape == (2 * I, H // 32) and w2_scale.shape == (H, I // 32)
        return cls.from_preshuffled(preshuffle_fp8(w13.view(u8)), w13_scale, preshuffle_fp8(w2.view(u8)), w2_scale)

    @classmethod
    def from_preshuffled(cls, w13, w13_scale, w2, w2_scale) -> "SharedWeights":
        """The weights as an MXFP8 linear holds them after AITER's ``shuffle_weight(w, (16, 16))`` (used as they are,
        no copy); scales row-major e8m0 per 32 K as ``from_row_major``."""
        from aiter.ops.shuffle import shuffle_scale_a16w4

        u8 = torch.uint8
        assert w13.shape == (2 * I, H) and w2.shape == (H, I) and w13.is_contiguous() and w2.is_contiguous()
        assert w13_scale.shape == (2 * I, H // 32) and w2_scale.shape == (H, I // 32)
        return cls(
            w13.view(u8),
            shuffle_scale_a16w4(w13_scale.view(u8).reshape(-1, H // 32), 1, True).view(u8).contiguous(),
            w2.view(u8),
            shuffle_scale_a16w4(w2_scale.view(u8).reshape(-1, I // 32), 1, False).view(u8).contiguous(),
        )


def preshuffle_fp8(w: torch.Tensor) -> torch.Tensor:
    """AITER's ``shuffle_weight(w, (16, 16))`` of a row-major ``[N, K]`` byte matrix: ``[N/16, K/32, 2, 16, 16 B]``."""
    n, k = w.shape
    return w.reshape(n // 16, 16, k // 32, 2, 16).permute(0, 2, 3, 1, 4).contiguous().reshape(n, k)


# variants run during warm-ups, and the ones first met after one (logged)
_warm_keys: set = set()
_compiled_after_warm_up: set = set()


def shared_blocker(epr: int) -> str | None:
    """None when a context of ``epr`` local experts can run the shared expert in its launch (it takes one more local
    expert slot)."""
    return None if epr + 1 <= NE_MAX else f"{epr} local experts leave no slot for the shared expert (at most {NE_MAX})"


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


@functools.cache
def _hip():
    lib = ops.load_hip_runtime()
    lib.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    lib.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _IpcHandle, ctypes.c_uint]
    return lib


def _alloc_pool(nbytes: int, device: torch.device) -> tuple[int, bytes]:
    """A hipMalloc pool (coarse-grained, never freed) -> (pointer, IPC handle bytes)."""
    hip = _hip()
    ptr = ctypes.c_void_p()
    with torch.cuda.device(device):
        rc = hip.hipMalloc(ctypes.byref(ptr), nbytes)
    assert rc == 0, f"hipMalloc({nbytes}) failed: {rc}"
    handle = _IpcHandle()
    rc = hip.hipIpcGetMemHandle(ctypes.byref(handle), ptr)
    assert rc == 0, f"hipIpcGetMemHandle failed: {rc}"
    return ptr.value, ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))


def _open_pool(handle: bytes, device: torch.device) -> int:
    hip = _hip()
    ptr = ctypes.c_void_p()
    h = _IpcHandle()
    ctypes.memmove(ctypes.addressof(h), handle, len(handle))
    with torch.cuda.device(device):
        rc = hip.hipIpcOpenMemHandle(ctypes.byref(ptr), h, 1)
    assert rc == 0, f"hipIpcOpenMemHandle failed: {rc}"
    return ptr.value


def _exchange(obj, rank: int, world: int, group) -> list:
    out = [[None] for _ in range(world)]
    out[rank][0] = obj
    ranks = sorted(dist.get_process_group_ranks(group=group))
    for i, r in enumerate(ranks):
        dist.broadcast_object_list(out[i], src=r, group=group, device="cpu")
    return [o[0] for o in out]


class ExpertParallel:
    """One rank's pool, control words and scratch (a collective: every rank of the group creates it, before graph
    capture). One per process serves every layer; two calls must not run concurrently on one device. Rank ``r`` owns
    the global experts ``48 r`` .. ``48 r + 47``."""

    def __init__(self, rank: int, world: int, group, device: torch.device, epr: int = E, shared: bool = False):
        """``shared``: calls may also run a layer's FP8 shared expert (``sw=SharedWeights``) on this rank's tokens
        (``shared_blocker``); calls without ``sw`` run the routed experts only."""
        assert world in (2, 4, 8) and 1 <= epr <= NE_MAX - shared
        self.rank, self.world, self.device, self.epr, self.group = rank, world, device, epr, group
        self.shared = shared
        self.layout = pool_layout(world, epr, shared)
        ptr, handle = _alloc_pool(self.layout["total"], device)
        ctl_ptr, ctl_handle = ops.allocate_shared_buffer_and_handle(CTL_BYTES)
        with torch.cuda.device(device):
            rc = _hip().hipMemset(ctypes.c_void_p(ctl_ptr), 0, CTL_BYTES)
        assert rc == 0, f"hipMemset(ctl) failed: {rc}"
        peers = _exchange((handle, ctl_handle), rank, world, group)
        pools = [ptr if r == rank else _open_pool(h, device) for r, (h, _) in enumerate(peers)]
        ctls = [ctl_ptr if r == rank else ops.open_mem_handle(h) for r, (_, h) in enumerate(peers)]
        self.pool_addrs = pools + [0] * (8 - world)
        self.ctl_addrs = ctls + [0] * (8 - world)
        self.loc = torch.zeros(24576, dtype=torch.int32, device=device)
        self.ready = torch.zeros((max_blocks(world, 16, epr, shared) + 1) * READY_STRIDE // 4, dtype=torch.int32,
                                 device=device)
        rows = max_blocks(world, 128, epr, shared) * 128
        self.q = torch.empty(rows * I, dtype=torch.uint8, device=device)
        self.s = torch.empty(rows * (I // 32), dtype=torch.uint8, device=device)
        self._rows = rows
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def warm_up(self, w: ExpertWeights, sw: SharedWeights | None = None, routed: bool = True) -> None:
        """A collective before graph capture: runs every variant a call can take (``variant_of``: token-count tier,
        the shared expert's schedule, MXFP8 / bf16 rows) once on batches nobody routes, so nothing compiles while
        serving. ``sw``: the variants with the shared expert; ``routed``: the routed-only ones too."""
        dev = self.device
        sets = ([None] if routed else []) + ([sw] if sw is not None else [])
        for s in sets:
            for m, rows_hint in _variant_inputs(s is not None).values():
                ids = torch.full((m, TOPK), -1, dtype=torch.int32, device=dev)
                tw = torch.zeros((m, TOPK), dtype=torch.float32, device=dev)
                self(torch.zeros((m, H), dtype=torch.bfloat16, device=dev), None, w, tw, ids, rows_hint=rows_hint,
                     sw=s)
                self(torch.zeros((m, H), dtype=torch.float8_e4m3fn, device=dev),
                     torch.zeros((m, H // 32), dtype=torch.uint8, device=dev), w, tw, ids, rows_hint=rows_hint, sw=s)
        self._warm = True
        torch.cuda.synchronize(dev)
        dist.barrier(group=self.group)

    def __call__(self, x, x_scales, w: ExpertWeights, topk_weights, topk_ids, out=None, rows_hint=None, sw=None):
        """The routed experts of this rank's ``m`` tokens over the experts of every rank: bf16 ``[m, 5120]``.
        ``x``: bf16 ``[m, 5120]`` (quantized in the dispatch) or MXFP8 e4m3 with its e8m0 ``x_scales`` ``[m, 160]``;
        ``topk_ids`` ``[m, 6]`` int32 physical expert ids, rank-major (an id outside [0, epr * world) is not routed),
        ``topk_weights`` FP32. Every rank calls it once per layer, idle ranks with ``m`` = 0 included. ``rows_hint``: a
        token count the tiles are sized for at least (a rank receives about ``6 x`` the mean count over the ranks).
        ``sw``: the layer's ``SharedWeights`` (a ``shared`` context; the output then includes the shared expert)."""
        assert sw is None or self.shared
        m = x.shape[0]
        assert 0 <= m <= MAX_TOKENS and x.shape[1] == H
        dev = x.device
        bm, kw, pf1, ni, nb1, tn2, pf2, nb2, hot, nwv, nw = config_for(sized_tokens(m, rows_hint))
        quant_in = x.dtype == torch.bfloat16
        if out is None:
            out = torch.empty((max(m, 1), H), dtype=torch.bfloat16, device=dev)
        tid = topk_ids.contiguous().int().view(-1)
        tw = topk_weights.contiguous().float().view(-1)
        xs = x_scales.view(torch.uint8).view(-1) if x_scales is not None else tid
        assert w.w13.numel() == self.epr * 2 * I * (H // 2), (w.w13.shape, self.epr)
        with_sw = sw is not None
        kw_c = dict(world=self.world, epr=self.epr, nd=ND, nw=nw, bm=bm, kw=kw, pf1=pf1, ni=ni, nb1=nb1, tn2=tn2,
                    pf2=pf2, nb2=nb2, hot=hot, nwv=nwv, quant_in=quant_in, shared=with_sw,
                    smode=shared_mode(m, rows_hint) if with_sw else "table")
        if getattr(self, "_warm", False):
            key = tuple(sorted(kw_c.items()))
            seen = _compiled_after_warm_up
            if key not in _warm_keys and key not in seen:
                seen.add(key)
                logger.warning("fused EP MoE: variant %s compiled after warm-up (m=%d, rows_hint=%s)", kw_c, m,
                               rows_hint)
        else:
            _warm_keys.add(tuple(sorted(kw_c.items())))
        fn = compile_fused(**kw_c)
        sh = sw if sw is not None else w  # unused operands of the routed-only launch
        _run_compiled(fn, x.view(-1) if quant_in else x.view(torch.uint8).view(-1), xs, tid, tw, w.w13.view(-1),
                      w.w13_scale.view(-1), self.q, self.s, w.w2.view(-1), w.w2_scale.view(-1), out, self.loc,
                      self.ready, sh.w13.view(-1), sh.w13_scale.view(-1), sh.w2.view(-1), sh.w2_scale.view(-1),
                      self.rank, m, self._rows, *self.pool_addrs, *self.ctl_addrs, torch.cuda.current_stream())
        return out[:m]
