# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Protocol adapted from AITER ``mega_moe_small_m.py`` (ROCm/aiter#7788).
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fused expert-parallel MoE layer: dispatch, GEMM1 (+ clamp-SwiGLU + MXFP8 quant), GEMM2 (+ route weights) and combine in
one persistent launch per rank (MXFP8 x MXFP4 on the gfx950 scaled MFMA, H 5120, I 2304, ``epr`` local experts, top 6).

The tile bodies, quantization and counter handshakes are those of ``moe/mxfp4_h5120_i2304_e48_top6/kernel.py``; the
symmetric-heap protocol (expert-owner row push, remote per-expert record counters, source arrival flags, combine by
peer writes) follows ROCm/aiter#7788 (``mega_moe_small_m.py``) with the changes below.

Memory (per rank: a hipMalloc pool mapped on every peer by IPC, ``pool_layout``, and uncached control words): a receive
arena with one fp8 row (+ e8m0 scales) per (source rank, token), written once per destination rank that owns an expert
of the token; per local expert a list of 8-byte route records ``(row | slot << 24, weight)`` filled through a remote
atomic counter (``cnt``, one memory channel each, double-buffered by call parity); the combine inbox
``[token, slot, 5120]`` bf16 that the peers' GEMM2 tiles write; per-source arrival flags and finish counters.

One call, per rank: workgroups ``[0, nd)`` dispatch their tokens (the last wave claims the record slots while the other
waves quantize and push rows); the last of them stores the rank's arrival flag into every rank's control words (a
two-level local ticket, no remote atomic contention). All ``nw`` workgroups then wait for the flags of all ranks, scan
the experts' row counts into a block table (blocks of ``bm`` rows of one expert) in LDS and pop work items: GEMM1
tiles block-major, then GEMM2 tiles block-major (a GEMM2 tile waits for its block's GEMM1 tiles, its weight loads are
in flight meanwhile). The first ``nw`` items come from one queue per XCD, the rest from one global queue, so a started
workgroup never waits for an item no running workgroup can take. A GEMM2 tile stages its route-weighted bf16 rows in
LDS and stores them in 16-byte write-through stores into the token owner's inbox; the last block adds 1 to this rank's
finish counter on every rank. Each workgroup then reduces its tokens once every rank's finish counter arrived: the six
slots in slot order, one bf16 rounding, no atomics into outputs. The last workgroup to retire resets the counters
(a two-level ticket). A call ends only after every rank's GEMM2 finished, so no rank starts the next call's dispatch
while a peer still reads its arena; a call needs no fences (every cross-rank store is a system-scope write-through
store whose completion is waited for before its flag).
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

H, I, E, TOPK = 5120, 2304, 48, 6  # E: the default local expert count (EPLB: any count up to NE_MAX per rank)
NE_MAX = 63  # the plan's wave scan and the counters hold up to 63 experts
LIMIT = 10.0
KT1, KT2 = H // 128, I // 128  # 128-K MFMA steps of GEMM1 / GEMM2
SC1 = 16  # cache policy bit: device-scope (write-through) stores
SYS = 0x11  # sc0 | sc1: system-coherent loads / write-through stores
READY_STRIDE = 256  # bytes between two blocks' counters (ready count, then consumer count)
TRACE = False  # True: phase timestamps of every workgroup (benchmark_timeline.py sets it before the first compile)
TRACE_WORDS = 32  # i32 words per workgroup, from word 4096 of the local state: 16 i64 timestamps and sums
TM = 1024  # tokens per rank the arenas hold
CNT_STRIDE = 256  # bytes between two expert counters: one remote atomic stream per memory channel
CTL_CNT = 0  # control words (uncached memory the peers write): per call parity 64 expert counters,
CTL_ARRIVE = 2 * 64 * CNT_STRIDE  # the dispatch arrival flag of every source rank (64 B apart),
CTL_FIN = CTL_ARRIVE + 16 * 64  # and its finish counter
CTL_BYTES = 65536
ARRIVE_GROUPS = 16  # workgroups of the dispatch count themselves in this many groups, the last of each in a final counter
LOC_EP, LOC_RETIRE, LOC_DONE = 0, 32, 48  # word indices of the local state
LOC_QH = 2560  # the first-wave work-queue heads of the 8 XCDs, 16 words apart
LOC_QG = 96  # the work-queue head of the items after the first wave
LOC_QS = 112  # the shared expert's work-queue head
XCDS = 8
LOC_RETIRE_G = 1024  # the retire counters of RETIRE_GROUPS workgroup groups, 16 words apart
LOC_ARR_G, LOC_ARR = 2048, 80  # the dispatch's group counters (16 words apart) and its final counter
RETIRE_GROUPS = 16


def pool_layout(world: int, epr: int = E, shared: bool = False) -> dict:
    """Byte offsets of a rank's pool: receive rows, their scales, route records, combine inbox. ``shared``: the
    shared expert is local expert ``epr`` (its records follow the routed ones) and slot ``TOPK`` of the inbox."""
    rx = 0
    rxs = rx + world * TM * H
    meta = rxs + (world * TM * (H // 32) + 4095) // 4096 * 4096
    slots = meta + ((epr + shared) * world * TM * 8 + 4095) // 4096 * 4096
    total = slots + TM * (TOPK + shared) * H * 2
    return {"rx": rx, "rxs": rxs, "meta": meta, "slots": slots, "total": total}


def max_blocks(world: int, block_m: int, epr: int = E, shared: bool = False) -> int:
    """Bound on the row blocks one rank can receive: every one of its experts pads by < ``block_m`` rows (the shared
    expert takes the rank's own ``TM`` tokens at most)."""
    return (world * TOPK + shared) * TM // block_m + epr + shared


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


def _mfma(a, b, acc, sa, sb, byte, *, w_first, w8=False):
    """Scaled 16x16x128 MFMA into AGPRs, FP4 weights x FP8 activations. ``w_first``: the weights are operand A
    (GEMM1, output ``[weight column, row]``); ``byte`` picks the weight scale's byte (op_sel); ``w8``: FP8 weights
    (the shared expert, an 8-dword operand)."""
    ty = T.vec(4, T.f32)
    if w_first:
        fmt, ob = ("cbsz:0 blgp:0" if w8 else "cbsz:4 blgp:0"), f"op_sel:[{byte % 2},0,0] op_sel_hi:[{byte // 2},0,0]"
    else:
        fmt, ob = "cbsz:0 blgp:4", f"op_sel:[0,{byte % 2},0] op_sel_hi:[0,{byte // 2},0]"
    # s_nop: LLVM inserts no wait states before an inline-asm MFMA (a register an MFMA reads right after a VALU or
    # accumulator-copy write returned stale data without it)
    src_c = "$0" if acc is not None else "0"
    asm = f"s_nop 1\nv_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {src_c}, $3, $4 {ob} {fmt}"
    ops = [_raw(a), _raw(b), _raw(sa), _raw(sb)]
    cons = "=a,v,v,v,v"
    if acc is not None:
        ops.append(_raw(acc))
        cons += ",0"
    return llvm.inline_asm(ty, ops, asm, cons, has_side_effects=True)


def _hold(xs):
    """Keep the required inline-MFMA latency before any accumulator reads."""
    if len(xs) == 1:  # one output cannot be an LLVM inline-asm struct
        return [llvm.inline_asm(T.vec(4, T.f32), [_raw(xs[0])], "s_nop 7\ns_nop 7\ns_nop 7", "=a,0",
                                has_side_effects=True)]
    ty = ir.Type.parse("!llvm.struct<(" + ", ".join(["vector<4xf32>"] * len(xs)) + ")>")
    cons = ",".join(["=a"] * len(xs) + [str(i) for i in range(len(xs))])
    v = llvm.inline_asm(ty, [_raw(x) for x in xs], "s_nop 7\ns_nop 7\ns_nop 7", cons, has_side_effects=True)
    return [llvm.extractvalue(T.vec(4, T.f32), v, [i]) for i in range(len(xs))]


def _lds_ptr(base, off):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(base + off)))


def _load8(rsrc, off, soff, plane=64):
    """K [16 q, 16 q + 16) and [64 + 16 q, 80 + 16 q) of a 128-K step (lane group q) as one 8-dword MFMA operand: the
    FP8 operand layout of the scaled MFMA, which pairs with the FP4 operand's K [32 q, 32 q + 32). ``plane``: bytes
    between the two 16-byte halves."""
    lo = Vec(buffer_ops.buffer_load(rsrc, off, vec_width=4, dtype=fx.Int32, soffset_bytes=soff))
    hi = Vec(buffer_ops.buffer_load(rsrc, off + plane // 4, vec_width=4, dtype=fx.Int32, soffset_bytes=soff))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _load8w(rsrc, off, soff, cache_modifier):
    """An FP8 weight operand (the shared expert): the ``_load8`` lane layout, the two 16-byte halves 1024 bytes
    apart, with the weight stream's cache policy."""
    lo = Vec(buffer_ops.buffer_load(rsrc, off, vec_width=4, dtype=fx.Int32, soffset_bytes=soff,
                                    cache_modifier=cache_modifier))
    hi = Vec(buffer_ops.buffer_load(rsrc, off + 256, vec_width=4, dtype=fx.Int32, soffset_bytes=soff,
                                    cache_modifier=cache_modifier))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _dma(rsrc, lds_addr, voff, soff):
    """Async ``buffer_load ... lds``: 16 bytes per lane into LDS at the wave-uniform ``lds_addr`` + 16 * lane; the
    caller closes the stage with ``asyncmark`` and waits with ``wait_asyncmark``."""
    lds = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_addr))))
    fx.rocdl.raw_ptr_buffer_load_async_lds(rsrc, lds.result, fx.Int32(16).ir_value(), fx.Int32(voff).ir_value(),
                                           fx.Int32(soff).ir_value(), fx.Int32(0).ir_value(),
                                           aux=convert_to_mlir_attr(0))


def _lds_load8(base, lo_off, hi_off):
    """Two 16-byte LDS reads as one 8-dword MFMA operand."""
    lo = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, lo_off), alignment=16))
    hi = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, hi_off), alignment=16))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _clamp_silu_mul(g, u):
    g = (g < fx.Float32(LIMIT)).select(g, fx.Float32(LIMIT))
    u = (u < fx.Float32(LIMIT)).select(u, fx.Float32(LIMIT))
    u = (u > fx.Float32(-LIMIT)).select(u, fx.Float32(-LIMIT))
    e = fx.Float32(fx.rocdl.exp2(T.f32, _raw(g * fx.Float32(-1.4426950408889634))))
    r = fx.Float32(fx.rocdl.rcp(T.f32, _raw(fx.Float32(1) + e)))
    return (g * r) * u


def _e8m0(amax):
    """e8m0 exponent of ceil_pow2(amax / 448), floored at 1; 255 (NaN / Inf) is not bumped."""
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    bump = ((u & 0x7FFFFF) != 0) & (e < 255)
    e = bump.select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def _fp8(old, a, b, scale, hi):
    """v_cvt_scalef32_pk_fp8_f32: (a, b) / scale -> 2 e4m3 into the low (``hi`` False) or high half of ``old``."""
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    old_v = llvm.bitcast(ty, fx.as_ir_value(old))
    res = llvm.call_intrinsic(ty, "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [old_v, fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(scale), fx.Boolean(hi).ir_value()], [], [])
    return fx.Int32(llvm.bitcast(T.i32, res))


_SCAN_DPP = ((0x111, 0xF, True), (0x112, 0xF, True), (0x114, 0xF, True), (0x118, 0xF, True),
             (0x142, 0xA, False), (0x143, 0xC, False))


def _wave_incl_scan(x):
    """Inclusive prefix sum of an i32 over the 64 lanes of a wave (DPP, no LDS)."""
    from flydsl._mlir.dialects import rocdl

    zero = _raw(fx.Int32(0))
    for ctrl, row_mask, bound in _SCAN_DPP:
        x = x + fx.Int32(rocdl.update_dpp(T.i32, zero, _raw(x), ctrl, row_mask, 0xF, bound))
    return x


def _tensor_addr(t):
    return fx.Int64(fx.ptrtoint(fx.get_iter(t)))


def _atomic_agent(op, addr, value):
    ptr_ty = fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4)
    ptr = fx.inttoptr(ptr_ty, fx.Int64(addr))
    return fx.Int32(llvm.AtomicRMWOp(op, ptr.llvm_ptr, fx.Int32(value).ir_value(), llvm.AtomicOrdering.monotonic,
                                     syncscope="agent", alignment=4).result)


def _poll(addr):
    """Thread 0's first read of the counter at ``addr`` (device scope; the other lanes' out-of-range offset drops
    theirs), issued before the tile's loads so its latency overlaps them: ``_await`` consumes it."""
    rsrc = buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=8)
    off = (fx.thread_idx.x == 0).select(fx.Int32(0), fx.Int32(0x7FFFFFF0))
    return fx.Int32(llvm.call_intrinsic(T.i32, "llvm.amdgcn.raw.ptr.buffer.atomic.add.i32",
                                        [_raw(fx.Int32(0)), _raw(rsrc), _raw(off), _raw(fx.Int32(0)),
                                         _raw(fx.Int32(SC1))], [], []))


@flyc.jit
def _await(addr, need, got, nap=2):
    """Thread 0 spins from the first read ``got`` until the counter reaches ``need`` (every producer stored its rows
    write-through, then counted); the workgroup waits at a barrier. No acquire fence: no load of this launch touched
    the producers' lines before the wait."""
    if fx.thread_idx.x == 0:
        while got < need:
            fx.rocdl.s_sleep(nap)
            got = _atomic_agent(llvm.AtomicBinOp.add, addr, 0)
    fx.gpu.barrier()


@flyc.jit
def _signal(addr):
    """Count this workgroup at the counter ``addr``: its stores retire first."""
    fx.rocdl.s_waitcnt(vmcnt=0)
    fx.gpu.barrier()
    if fx.thread_idx.x == 0:
        _atomic_agent(llvm.AtomicBinOp.add, addr, 1)




def _sel(vals, idx):
    """``vals[idx]`` of a list of i64 values (the ranks' addresses) by a select chain."""
    r = vals[0]
    for i in range_constexpr(1, len(vals)):
        r = (idx == i).select(vals[i], r)
    return r


def _gptr(addr, dtype=fx.Int32, alignment=4):
    ptr_ty = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, alignment)
    return fx.inttoptr(ptr_ty, fx.Int64(addr))


def _atomic_sys_add(addr, value):
    """System-scope fetch-and-add on an i32 word (a peer's control word); returns the old value."""
    return fx.Int32(fx.atomic_add(_gptr(addr), fx.Int32(value), syncscope=fx.rocdl.SyncScope.OneAs))


def _load_sys(addr):
    """Volatile system-visible i32 load (a counter another rank or workgroup updates)."""
    return fx.Int32(fx.generic_load(_gptr(addr), volatile=True, memory_order=fx.AtomicOrdering.Monotonic,
                                    syncscope=fx.rocdl.SyncScope.OneAs))


def _store128_sys(addr, data):
    """System-scope write-through store of 16 bytes (the caller waits for it with ``s_waitcnt vmcnt(0)``)."""
    llvm.InlineAsmOp(None, [_raw(fx.Int64(addr)), _raw(data)], "global_store_dwordx4 $0, $1, off sc0 sc1", "v,v",
                     has_side_effects=True)


def _store64_sys(addr, value):
    """System-scope write-through store of 8 bytes (a peer's inbox or route record)."""
    fx.generic_store(_gptr(addr, fx.Int64, 8), fx.Int64(value), memory_order=fx.AtomicOrdering.Monotonic,
                     syncscope=fx.rocdl.SyncScope.OneAs)


DONE_TARGET = 1 << 24  # shared mode: ``done`` reaches this when the plan's credit and every block are in


@functools.cache
def _retire_fin_for(world, shared=False):
    @flyc.jit
    def retire(addr, consumers, done, nblk, ctls, me):
        """A GEMM2 tile's last act (its stores retired): counts itself at ``addr + 4``; the last of the block's
        ``consumers`` resets the block's counters and counts the block at ``done``; the last block adds 1 to the
        finish word of this rank on every rank. ``shared``: the shared expert's blocks may retire before the plan
        knows the block count, so the plan adds ``DONE_TARGET - blocks`` to ``done`` and the add that lands on
        ``DONE_TARGET`` (``nblk`` unused) signals."""
        if fx.thread_idx.x == 0:
            old = _atomic_agent(llvm.AtomicBinOp.add, addr + fx.Int64(4), 1)
            if old == consumers - 1:
                _atomic_agent(llvm.AtomicBinOp.xchg, addr, 0)
                _atomic_agent(llvm.AtomicBinOp.xchg, addr + fx.Int64(4), 0)
                blocks = _atomic_agent(llvm.AtomicBinOp.add, done, 1)
                if const_expr(shared):
                    last = blocks == DONE_TARGET - 1
                else:
                    last = blocks == nblk - 1
                if last:
                    for r in range_constexpr(world):
                        _atomic_sys_add(ctls[r] + (CTL_FIN + 64 * me), 1)

    return retire


@functools.cache
def _gemm1_tile(*, world, epr, kw, pf, bm, ni, nbuf, nwv, hot=False, w8=False, shared=False):
    """The GEMM1 tile body ``tile(base, mb, nb, expert, j0, cnt, multi, rx, rxs, meta, W, WS, Q, S, rows, ready)`` of
    block ``mb`` (rows ``j0`` .. ``j0 + bm`` of ``expert``'s route records, ``cnt`` of them valid), column tile
    ``nb`` (``base`` its LDS), and its columns per tile and LDS bytes. ``rx`` / ``rxs`` / ``meta``: addresses of
    the receive rows, scales and route records. ``nbuf`` > 0: the activation rows of the block stream through an
    ``nbuf``-stage LDS ring by async DMA (gathered by arena row, written in MFMA fragment order) and every wave
    reads them from there (``kw`` 1). ``nwv`` waves per workgroup (8: two waves per SIMD, ``bm`` >= 64). The stores
    are write-through and counted at ``ready``. ``w8``: the body of the shared expert (``W`` / ``WS`` its FP8
    weights and scales alone, ``expert`` only picks its route records); ``shared``: the records hold ``epr + 1``
    experts."""
    assert kw in (1, 2, 4) and bm in (16, 32, 64, 128) and ni in (2, 4) and (nbuf == 0 or kw == 1 and bm >= 32)
    assert nwv == 4 or bm >= 64 and nbuf > 0 and kw == 1
    nw = nwv // kw
    tn, kt, mr = nw * 16 * ni, KT1 // kw, bm // 16
    assert kt % 2 == 0 and I % tn == 0  # one weight-scale word covers two K steps
    sag = 4 if kt % 4 == 0 else 2  # K steps per activation-scale load
    nacc = mr * ni * 2
    apipe = nbuf > 0 and bm >= 32  # the MFMAs of one row tile run under the LDS read of the next
    pitch = bm * 128  # one ring stage: bm rows x one 128-K step
    sc_rounds = -(-(-(-(bm * (H // 32)) // 1024)) // nwv)  # DMA rounds of the block's scale tile (bm rows x 160 B)
    lds = max(4 * nacc * 64 * 16 if kw > 1 else 0, nbuf * pitch + (sc_rounds * nwv * 1024 if nbuf else 0), 16)
    arena = world * TM
    st_kw = {"cache_modifier": SC1}

    @flyc.jit
    def tile(base, mb, nb, expert, j0, js, cnt, multi, rx, rxs, meta, W, WS, Q, S, rows, ready):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        nk, kk = wave % nw, wave // nw
        def run(wcm):
            col = nb * tn + nk * 16 * ni
            ar = buffer_ops.create_buffer_resource_from_addr(rx, num_records_bytes=arena * H)
            sr = buffer_ops.create_buffer_resource_from_addr(rxs, num_records_bytes=arena * (H // 32))
            mr_ = buffer_ops.create_buffer_resource_from_addr(meta, num_records_bytes=(epr + shared) * arena * 8)
            if const_expr(w8):
                wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=2 * I * H)
                ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=I * (H // 16))
            else:
                wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=2 * I * H // 2,
                                                       base_byte_offset=fx.Int64(expert) * (2 * I * H // 2))
                ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=epr * I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * I)
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))

            def row_arena(r):
                j = j0 + r * js
                ok = j < cnt
                w0 = fx.Int32(buffer_ops.buffer_load(mr_, (expert * arena + j) * 2, vec_width=1, dtype=fx.Int32,
                                                     mask=ok, cache_modifier=SYS))
                return ok.select(w0 & 0xFFFFFF, fx.Int32(arena))

            tok = [row_arena(mi * 16 + l16) for mi in range_constexpr(mr)]
            ad = [(tok[mi] * H + kk * (kt * 128) + q16 * 16) // 4 for mi in range_constexpr(mr)]
            sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(mr)]
            wstep = 2048 if w8 else 1024  # weight bytes of one 16-column tile per 128-K step
            # FP4: gate and up tiles interleaved per 16 columns; FP8 (the shared expert's gate_up linear as AITER
            # preshuffled it, (16, 16)): all gate tiles, then all up tiles
            wd = [[((((gu * (I // 16) + col // 16 + j) if w8 else ((col // 16 + j) * 2 + gu)) * KT1 * wstep
                     + q16 * 256 + l16 * 16) // 4 + kk * kt * (wstep // 4))
                   for gu in range_constexpr(2)] for j in range_constexpr(ni)]
            wexp = 0 if w8 else expert
            swd = [((wexp * (I // 16) + col // 16 + j) * (KT1 // 2)) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64
                   for j in range_constexpr(ni)]

            def wload(j, gu, k):
                if const_expr(w8):
                    return _load8w(wr, wd[j][gu], k * wstep, wcm)
                return buffer_ops.buffer_load(wr, wd[j][gu], vec_width=4, dtype=fx.Int32, soffset_bytes=k * wstep,
                                              cache_modifier=wcm)
            if const_expr(nbuf):
                # DMA slot d of a stage: row tile d // 2, K half d % 2; this wave issues d = wave + nwv j
                dma_src = []
                for j in range_constexpr(2 * mr // nwv):
                    d = wave + nwv * j
                    t_d = row_arena((d // 2) * 16 + l16)
                    dma_src.append(t_d * H + (d % 2) * 64 + q16 * 16)

                # scale tile DMA: lane chunk n = (nwv q + wave) * 64 + lane of 16 B, row n // 10 (rows past the tile
                # read a valid row and land in the padding)
                sc_src = []
                for q in range_constexpr(sc_rounds):
                    n = (wave + nwv * q) * 64 + lane
                    r = n // (H // 32 // 16)
                    r = (r < bm).select(r, fx.Int32(bm - 1))
                    t_r = row_arena(r)
                    sc_src.append(t_r * (H // 32) + (n % (H // 32 // 16)) * 16)

                def issue(t):
                    for j in range_constexpr(2 * mr // nwv):
                        _dma(ar, base + (t % nbuf) * pitch + (wave + nwv * j) * 1024, dma_src[j], t * 128)
                    if const_expr(t == 0):
                        for q in range_constexpr(sc_rounds):
                            _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, sc_src[q], 0)
                    fx.rocdl.asyncmark()

            sav = [None] * mr  # the activation scales of `sag` K steps: one load per row tile
            sbv = [None]  # the weight scales of 2 K steps: one load per column tile

            def load_vec(k):
                if const_expr(nbuf):
                    aa = None
                else:
                    aa = [_load8(ar, ad[mi], k * 128) for mi in range_constexpr(mr)]
                sa = None
                if const_expr(not nbuf):
                    if const_expr(k % sag == 0):
                        for mi in range_constexpr(mr):
                            sav[mi] = Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=sag, dtype=fx.Int32,
                                                                 soffset_bytes=k * 4))
                    sa = [(fx.Int32(sav[mi][k % sag]) >> (q16 * 8)) & 255 for mi in range_constexpr(mr)]
                bb = [[wload(j, gu, k) for gu in range_constexpr(2)] for j in range_constexpr(ni)]
                if const_expr(k % 2 == 0):
                    sbv[0] = [buffer_ops.buffer_load(ws, swd[j], vec_width=1, dtype=fx.Int32,
                                                     soffset_bytes=(k // 2) * 256) for j in range_constexpr(ni)]
                return aa, sa, bb, sbv[0]

            def lds_sa(k):
                return [(fx.Int32(llvm.load(T.i32, _lds_ptr(base, nbuf * pitch + (mi * 16 + l16) * (H // 32) + k * 4),
                                            alignment=4)) >> (q16 * 8)) & 255 for mi in range_constexpr(mr)]

            def load_pieces(k):
                """The loads of ``load_vec(k)`` as callables, issued one by one between the MFMAs of a step."""
                bb = [[None] * 2 for _ in range(ni)]
                pcs = []
                for j in range_constexpr(ni):
                    for gu in range_constexpr(2):
                        def load_b(j=j, gu=gu):
                            bb[j][gu] = wload(j, gu, k)
                        pcs.append(load_b)
                if const_expr(k % 2 == 0):
                    def load_sb():
                        sbv[0] = [buffer_ops.buffer_load(ws, swd[j], vec_width=1, dtype=fx.Int32,
                                                         soffset_bytes=(k // 2) * 256) for j in range_constexpr(ni)]
                    pcs.append(load_sb)

                def finish():
                    return None, None, bb, sbv[0]

                return pcs, finish

            acc = [[[None] * 2 for _ in range(ni)] for _ in range(mr)]
            if const_expr(apipe):

                def lds_frag(k, mi):
                    st = base + (k % nbuf) * pitch
                    return _lds_load8(st, (mi * 2) * 1024 + lane * 16, (mi * 2 + 1) * 1024 + lane * 16)

                for t in range_constexpr(nbuf - 1):
                    issue(t)
                ring = [load_vec(k) for k in range_constexpr(pf)]
                fx.rocdl.wait_asyncmark(min(nbuf - 2, kt - 1))
                fx.gpu.barrier()
                nxt = lds_frag(0, 0)
                issue(nbuf - 1)
                for k in range_constexpr(kt):
                    _, _, bb, sb = ring.pop(0)
                    sa = lds_sa(k)
                    pcs, finish = load_pieces(k + pf) if k + pf < kt else ([], None)
                    gap = max(1, (mr * ni * 2) // max(len(pcs), 1))  # MFMAs between two of the next step's loads
                    n_mfma = 0
                    for mi in range_constexpr(mr):
                        cur = nxt
                        # the next row tile's fragment is read while this one's MFMAs run; the last one reads step
                        # k + 1's first, once its stage is in LDS (every wave is done reading step k - 1's)
                        if const_expr(mi + 1 < mr):
                            nxt = lds_frag(k, mi + 1)
                        elif const_expr(k + 1 < kt):
                            fx.rocdl.wait_asyncmark(min(nbuf - 2, kt - 2 - k))
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                            fx.gpu.barrier()
                            nxt = lds_frag(k + 1, 0)
                            if const_expr(k + nbuf < kt):
                                issue(k + nbuf)
                        for j in range_constexpr(ni):
                            for gu in range_constexpr(2):
                                if pcs and n_mfma % gap == 0:  # the next step's loads, spread over the MFMAs
                                    pcs.pop(0)()
                                n_mfma += 1
                                acc[mi][j][gu] = _mfma(bb[j][gu], cur, acc[mi][j][gu], sb[j], sa[mi],
                                                       (k % 2) * 2 + gu, w_first=True, w8=w8)
                    for _ in range_constexpr(len(pcs)):
                        pcs.pop(0)()
                    if finish is not None:
                        ring.append(finish())
            else:
                if const_expr(nbuf):
                    for t in range_constexpr(nbuf - 1):
                        issue(t)
                ring = [load_vec(k) for k in range_constexpr(pf)]
                for k in range_constexpr(kt):
                    if const_expr(nbuf):
                        fx.rocdl.wait_asyncmark(min(nbuf - 2, kt - 1 - k))
                        fx.gpu.barrier()
                    if const_expr(k + pf < kt):
                        ring.append(load_vec(k + pf))
                    aa, sa, bb, sb = ring.pop(0)
                    if const_expr(nbuf):
                        sa = lds_sa(k)
                        st = base + (k % nbuf) * pitch
                        aa = [_lds_load8(st, (mi * 2) * 1024 + lane * 16, (mi * 2 + 1) * 1024 + lane * 16)
                              for mi in range_constexpr(mr)]
                        if const_expr(k + nbuf - 1 < kt):
                            issue(k + nbuf - 1)
                    for mi in range_constexpr(mr):
                        for j in range_constexpr(ni):
                            for gu in range_constexpr(2):
                                acc[mi][j][gu] = _mfma(bb[j][gu], aa[mi], acc[mi][j][gu], sb[j], sa[mi],
                                                       (k % 2) * 2 + gu, w_first=True, w8=w8)
            flat = _hold([acc[mi][j][gu] for mi in range(mr) for j in range(ni) for gu in range(2)])
            if const_expr(kw > 1):
                for j in range_constexpr(nacc):
                    llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((wave * nacc + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k in range_constexpr(1, kw):
                    for j in range_constexpr(nacc):
                        other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(
                            base, (((nk + k * nw) * nacc + j) * 64 + lane) * 16), alignment=16))
                        vals[j] = vals[j] + other
                for mi in range_constexpr(mr):
                    rblk = mb * mr + mi
                    for g in range_constexpr(ni // 2):
                        y = [[_clamp_silu_mul(fx.Float32(vals[mi * ni * 2 + (2 * g + t) * 2][v]),
                                              fx.Float32(vals[mi * ni * 2 + (2 * g + t) * 2 + 1][v]))
                              for v in range_constexpr(4)] for t in range_constexpr(2)]
                        amax = fx.math.absf(y[0][0])
                        for t in range_constexpr(2):
                            for v in range_constexpr(4):
                                z = fx.math.absf(y[t][v])
                                amax = (amax > z).select(amax, z)
                        for sh in range_constexpr(2):
                            z = amax.shuffle_xor(16 << sh, 64)
                            amax = (amax > z).select(amax, z)
                        e = _e8m0(amax)
                        scale = (e << 23).bitcast(fx.Float32)
                        for t in range_constexpr(2):
                            pk = _fp8(fx.Int32(0), y[t][0], y[t][1], scale, False)
                            pk = _fp8(pk, y[t][2], y[t][3], scale, True)
                            c16 = col // 16 + 2 * g + t  # 16-column tile
                            off = (rblk * (KT2 * 2048) + (c16 // 8) * 2048 + ((c16 % 8) // 4) * 1024
                                   + ((c16 % 4) * 16 + l16) * 16 + q16 * 4)
                            buffer_ops.buffer_store(pk, qr, off // 4, mask=tok[mi] < arena, **st_kw)
                        sg = col // 32 + g
                        s_off = rblk * (KT2 * 64) + (sg // 4) * 64 + l16 * 4 + sg % 4
                        buffer_ops.buffer_store(e.to(fx.Int8), ss, s_off,
                                                offset_is_bytes=True, mask=(tok[mi] < arena) & (q16 == 0), **st_kw)

        if const_expr(hot):
            if multi:
                run(0)
            else:
                run(2)
        else:
            run(2)
        _signal(ready + fx.Int64(mb) * READY_STRIDE)

    return tile, tn, lds


@functools.cache
def _gemm2_tile(*, world, epr, tn, bm, pf, nbuf, signal, hot, nwv, w8=False, shared=False):
    """The GEMM2 tile body ``tile(base, mb, nb, expert, j0, cnt, multi, meta, Q, QS, W, WS, pools, rows, ready, done,
    nblk, ctls, me)`` of block ``mb`` (rows ``j0`` .. of ``expert``'s route records, ``cnt`` valid) and column tile
    ``nb``, and its LDS bytes. ``signal`` = GEMM1's tiles per block: the tile waits for them at ``ready`` after its
    weight loads are in flight. The route-weighted bf16 rows go through an LDS tile to 16-byte write-through stores
    of whole rows into row ``slot`` of token ``token`` in the combine inbox of the row's source rank (``pools`` the
    ranks' pool addresses). ``multi``: the expert has several blocks (``hot``: its weights are read from the cache).
    ``nwv`` waves per workgroup (8: two waves per SIMD, ``bm`` >= 64, ``tn`` 256). ``w8`` / ``shared`` as
    ``_gemm1_tile`` (the inbox then holds ``TOPK + 1`` slots per token)."""
    assert tn in (128, 256, 512) and bm in (16, 32, 64, 128) and H % tn == 0 and (nbuf == 0 or bm >= 32)
    assert nwv == 4 and tn <= 256 or bm >= 64 and nbuf > 0 and tn >= 256
    ni, mr = tn // (16 * nwv), bm // 16
    tpr = tn // 8  # threads of an output row, 16 bytes each
    rpp = 64 * nwv // tpr  # rows per store pass
    pitch = bm * 128
    sc_bytes = (bm * (I // 32) + 1023) // 1024 * 1024  # the block's activation scale tile, staged in LDS
    row_b = tn * 2 + 16  # bytes per row of the bf16 output tile: the pad rotates the 16 rows of a store over the banks
    lds = max(nbuf * pitch + (sc_bytes if nbuf else 0), bm * row_b, 16)
    apipe = nbuf > 0 and bm >= 32  # the MFMAs of one row tile run under the LDS read of the next
    arena = world * TM
    slots_off = pool_layout(world, epr, shared)["slots"]
    nslot = TOPK + shared
    retire = _retire_fin_for(world, shared)

    @flyc.jit
    def tile(base, mb, nb, expert, j0, js, cnt, multi, meta, A, AS, W, WS, pools, rows, ready, done, nblk, ctls, me):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16

        def run(wcm):
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=rows * I)
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=rows * (I // 32))
            if const_expr(w8):
                wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=H * I)
                sw = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=H * (I // 32))
            else:
                wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=H * I // 2,
                                                       base_byte_offset=fx.Int64(expert) * (H * I // 2))
                sw = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=epr * H * (I // 32))
            mr_ = buffer_ops.create_buffer_resource_from_addr(meta, num_records_bytes=(epr + shared) * arena * 8)
            ad = [((mb * mr + mi) * (KT2 * 2048) + lane * 16) // 4 for mi in range_constexpr(mr)]
            sd = [(mb * mr + mi) * (KT2 * 16) + l16 for mi in range_constexpr(mr)]
            wstep = 2048 if w8 else 1024  # weight bytes of one 16-column tile per 128-K step
            wd = [((nb * (tn // 16) + wave * ni + j) * KT2 * wstep + q16 * 256 + l16 * 16) // 4
                  for j in range_constexpr(ni)]
            wexp = 0 if w8 else expert
            swd = [((wexp * (H // 32) + nb * (tn // 32) + (wave * ni + j) // 2) * (KT2 // 2)) * 64 + q16 * 16 + l16
                   for j in range_constexpr(ni)]
            if const_expr(nbuf):
                # DMA slot d of a stage: row tile d // 2, half d % 2; this wave issues d = wave + nwv j
                dma_src = [((mb * mr + (wave + nwv * j) // 2) * (KT2 * 2048) + ((wave + nwv * j) % 2) * 1024
                            + lane * 16) for j in range_constexpr(2 * mr // nwv)]

                def issue(t):
                    for j in range_constexpr(2 * mr // nwv):
                        _dma(ar, base + (t % nbuf) * pitch + (wave + nwv * j) * 1024, dma_src[j], t * 2048)
                    if const_expr(t == 0):
                        for q in range_constexpr((sc_bytes // 1024 + nwv - 1) // nwv):
                            if const_expr((q + 1) * nwv <= sc_bytes // 1024):
                                _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, lane * 16,
                                     mb * bm * (I // 32) + (q * nwv + wave) * 1024)
                            else:
                                if wave < sc_bytes // 1024 - q * nwv:
                                    _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, lane * 16,
                                         mb * bm * (I // 32) + (q * nwv + wave) * 1024)
                    fx.rocdl.asyncmark()

            sbv = [None]  # the weight scales of 2 K steps: one load per column tile

            def load_w(k):
                if const_expr(w8):
                    bb = [_load8w(wr, wd[j], k * wstep, wcm) for j in range_constexpr(ni)]
                else:
                    bb = [buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024,
                                                 cache_modifier=wcm) for j in range_constexpr(ni)]
                if const_expr(k % 2 == 0):
                    sbv[0] = [buffer_ops.buffer_load(sw, swd[j], vec_width=1, dtype=fx.Int32,
                                                     soffset_bytes=(k // 2) * 256) for j in range_constexpr(ni)]
                return bb, sbv[0]

            def load_a(k):
                if const_expr(nbuf):
                    return None, None
                aa = [_load8(ar, ad[mi], k * 2048, 1024) for mi in range_constexpr(mr)]
                sa = [(fx.Int32(buffer_ops.buffer_load(sr, sd[mi], vec_width=1, dtype=fx.Int32,
                                                       soffset_bytes=k * 64)) >> (q16 * 8)) & 255
                      for mi in range_constexpr(mr)]
                return aa, sa

            def lds_sa(k):
                return [(fx.Int32(llvm.load(T.i32, _lds_ptr(base, nbuf * pitch + ((mi * KT2 + k) * 16 + l16) * 4),
                                            alignment=4)) >> (q16 * 8)) & 255 for mi in range_constexpr(mr)]

            acc = [[None] * ni for _ in range(mr)]

            def meta_word(row, which):
                j = j0 + row * js
                return fx.Int32(buffer_ops.buffer_load(mr_, (expert * arena + j) * 2 + which, vec_width=1,
                                                       dtype=fx.Int32, mask=j < cnt, cache_modifier=SYS))

            epi_w = [meta_word(mi * 16 + l16, 1).bitcast(fx.Float32) for mi in range_constexpr(mr)]
            epi_dst = []
            for rr in range_constexpr(bm // rpp):
                row = rr * rpp + tx // tpr
                ok = (j0 + row * js) < cnt
                w0 = meta_word(row, 0)
                token_row, slot = w0 & 0xFFFFFF, w0.shrui(fx.Int32(24))
                src = ok.select(token_row // TM, fx.Int32(0))
                epi_dst.append((ok, _sel(pools, src) + slots_off
                                + ((fx.Int64(token_row % TM) * nslot + fx.Int64(slot)) * H) * 2))
            counter = ready + fx.Int64(mb) * READY_STRIDE
            got = _poll(counter)
            wring = [load_w(k) for k in range_constexpr(pf)]
            _await(counter, signal, got)
            if const_expr(nbuf):
                for t in range_constexpr(nbuf - 1):
                    issue(t)
            aring = [load_a(k) for k in range_constexpr(pf)]

            def lds_frag(k, mi):
                st = base + (k % nbuf) * pitch
                return _lds_load8(st, (mi * 2) * 1024 + lane * 16, (mi * 2 + 1) * 1024 + lane * 16)

            if const_expr(apipe):
                fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 1))
                fx.gpu.barrier()
                nxt = lds_frag(0, 0)
                issue(nbuf - 1)
            for k in range_constexpr(KT2):
                if const_expr(nbuf and not apipe):
                    fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 1 - k))
                    fx.gpu.barrier()
                if const_expr(k + pf < KT2):
                    wring.append(load_w(k + pf))
                    aring.append(load_a(k + pf))
                bb, sb = wring.pop(0)
                aa, sa = aring.pop(0)
                if const_expr(nbuf):
                    sa = lds_sa(k)
                if const_expr(apipe):
                    for mi in range_constexpr(mr):
                        cur = nxt
                        # the next row tile's fragment is read while this one's MFMAs run; the last one reads step
                        # k + 1's first, once its stage is in LDS
                        if const_expr(mi + 1 < mr):
                            nxt = lds_frag(k, mi + 1)
                        elif const_expr(k + 1 < KT2):
                            fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 2 - k))
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                            fx.gpu.barrier()
                            nxt = lds_frag(k + 1, 0)
                            if const_expr(k + nbuf < KT2):
                                issue(k + nbuf)
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma(bb[j], cur, acc[mi][j], sb[j], sa[mi], (k % 2) * 2 + j % 2,
                                               w_first=True, w8=w8)
                else:
                    if const_expr(nbuf):
                        aa = [lds_frag(k, mi) for mi in range_constexpr(mr)]
                        if const_expr(k + nbuf - 1 < KT2):
                            issue(k + nbuf - 1)
                    for mi in range_constexpr(mr):
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma(bb[j], aa[mi], acc[mi][j], sb[j], sa[mi],
                                               (k % 2) * 2 + j % 2, w_first=True, w8=w8)
            flat = _hold([acc[mi][j] for mi in range(mr) for j in range(ni)])
            fx.gpu.barrier()
            for mi in range_constexpr(mr):
                weight = epi_w[mi]
                for j in range_constexpr(ni):
                    v = Vec(flat[mi * ni + j])
                    lo = Vec.from_elements([v[0] * weight, v[1] * weight], fx.Float32).to(fx.BFloat16)
                    hi = Vec.from_elements([v[2] * weight, v[3] * weight], fx.Float32).to(fx.BFloat16)
                    col = wave * (16 * ni) + j * 16 + q16 * 4
                    llvm.StoreOp(_raw(Vec.from_elements([lo.bitcast(fx.Int32)[0], hi.bitcast(fx.Int32)[0]], fx.Int32)),
                                 _lds_ptr(base, (mi * 16 + l16) * row_b + col * 2), alignment=8)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            for rr in range_constexpr(bm // rpp):
                row = rr * rpp + tx // tpr
                ok, dst = epi_dst[rr]
                col = tx % tpr * 8
                v = llvm.load(T.vec(4, T.i32), _lds_ptr(base, row * row_b + col * 2), alignment=16)
                if ok:
                    _store128_sys(dst + (nb * tn + col) * 2, v)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            retire(counter, H // tn, done, nblk, ctls, me)

        # an expert with several blocks reads its weights once per block: cached loads let concurrent blocks
        # share them in L2, a lone block streams them non-temporally
        if const_expr(hot):
            if multi:
                run(0)
            else:
                run(2)
        else:
            run(2)

    return tile, lds


SHARED_PF = (1, 3)  # prefetch depth cap of the shared expert's GEMM1 / GEMM2 tiles in the 8-wave tiers

REDUCE_SPLIT = 4  # workgroups per token in the combine: one 8-column chunk per thread, 160 threads


@functools.cache
def _reduce_tile(*, world, epr, shared=False):
    """The combine body ``tile(token, split, TID, slots, OUT, m)``: columns ``split * 1280`` .. of the bf16 inbox rows
    of ``token`` summed in slot order in FP32 and rounded once to ``OUT[token]``; a slot whose expert id is outside
    [0, epr * world) counts as zero. ``shared``: slot ``TOPK``, the shared expert's, is always summed (last)."""
    nslot = TOPK + shared
    cols = 8  # bf16 per thread
    per = H // cols // REDUCE_SPLIT  # chunks per split

    @flyc.jit
    def tile(token, split, TID, slots, OUT, m):
        tx = fx.thread_idx.x
        sr = buffer_ops.create_buffer_resource_from_addr(slots, num_records_bytes=TM * nslot * H * 2)
        outr = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
        c = split * per + tx
        ok = tx < per
        raw = []
        for s in range_constexpr(nslot):
            if const_expr(s < TOPK):
                e_s = fx.Int32(TID[token * TOPK + s])
                routed = (e_s >= 0) & (e_s < epr * world)
            else:
                routed = fx.Boolean(True)
            raw.append(Vec(buffer_ops.buffer_load(sr, ((token * nslot + s) * H + c * cols) // 2, vec_width=4,
                                                  dtype=fx.Int32, mask=ok & routed, cache_modifier=SYS)))
        acc = [None] * cols
        for s in range_constexpr(nslot):
            for j in range_constexpr(cols // 2):
                dw = fx.Int32(raw[s][j])
                halves = ((dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32))
                for h, v in enumerate(halves):
                    acc[j * 2 + h] = v if s == 0 else acc[j * 2 + h] + v
        packed = [Vec.from_elements([acc[2 * j], acc[2 * j + 1]], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
                  for j in range_constexpr(cols // 2)]
        buffer_ops.buffer_store(Vec.from_elements(packed, fx.Int32), outr, (token * H + c * cols) // 2, mask=ok)

    return tile



def _uniform(v):
    """An i32 value that is the same in every lane, in SGPRs."""
    return fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(v))))


def _xcc_id():
    """The XCD (die) this wave runs on, the same in every lane."""
    return fx.Int32(llvm.InlineAsmOp(T.i32, [], "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID, 0, 4)", "=s",
                                     has_side_effects=True).result)


def _rt():
    """The 100 MHz constant clock (``s_memrealtime``), i64."""
    return fx.Int64(llvm.InlineAsmOp(T.i64, [], "s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s", has_side_effects=True).result)


@flyc.jit
def _trace(loc, bid, event):
    if const_expr(TRACE):
        if fx.thread_idx.x == 0:
            fx.generic_store(_gptr(loc + (4096 + bid * TRACE_WORDS + event * 2) * 4, fx.Int64, 8), _rt())


def _store32_sys(addr, value):
    fx.generic_store(_gptr(addr), fx.Int32(value), memory_order=fx.AtomicOrdering.Monotonic,
                     syncscope=fx.rocdl.SyncScope.OneAs)


PLAN_IDS = 1024  # byte offset of the dispatch's route ids in the plan region of LDS
PLAN_BYTES = 2048


@functools.cache
def _dispatch_phase(*, world, epr, nd, nt, quant_in, shared=False):
    """The dispatch of workgroup ``bid`` (tokens ``bid * tc`` .. of ``tc = ceil(m / nd)``). The last wave claims a
    record slot on the owner of every route of the workgroup's tokens through a remote counter and writes the record
    there (its atomics do not hold up the others); the other waves send each token's fp8 row and e8m0 scales to
    the arena row ``me * TM + token`` of every distinct rank that owns one of its experts (a thread owns 16 columns,
    two threads one scale group, eight threads one scale word). The workgroup then adds 1 to the ``arrive`` word of
    every rank. ``shared``: every token's row also goes to this rank (the shared expert's input) and the last wave
    writes the token's record of local expert ``epr`` (slot ``TOPK``, weight 1) at its token index."""
    layout = pool_layout(world, epr, shared)
    pw = nt - 64  # threads that send rows
    chunks = H // 16
    passes = (chunks + pw - 1) // pw
    max_tok = (TM + nd - 1) // nd
    assert max_tok * TOPK <= 64

    @flyc.jit
    def dispatch(base, bid, me, m, ep, par, X, XS, TID, TW, pools, ctls, loc):
        tx = fx.thread_idx.x
        ids_lds = base + PLAN_IDS
        tc = (m + (nd - 1)) // nd
        tok0 = bid * tc
        ntok = (m - tok0 < tc).select(m - tok0, tc)
        ntok = (ntok > 0).select(ntok, fx.Int32(0))
        tidr = buffer_ops.create_buffer_resource(TID, max_size=False, num_records_bytes=m * TOPK * 4)
        twr = buffer_ops.create_buffer_resource(TW, max_size=False, num_records_bytes=m * TOPK * 4)
        xr = buffer_ops.create_buffer_resource(X, max_size=False, num_records_bytes=m * (H * 2 if quant_in else H))
        if const_expr(not quant_in):
            xsr = buffer_ops.create_buffer_resource(XS, max_size=False, num_records_bytes=m * (H // 32))
        r = tx - pw
        tt, k = r // TOPK, r % TOPK
        ok = (tt < ntok) & (r < max_tok * TOPK)
        idx = (tok0 + tt) * TOPK + k
        eid = fx.Int32(0)
        wbits = fx.Int32(0)
        if tx >= pw:
            eid = fx.Int32(buffer_ops.buffer_load(tidr, idx, vec_width=1, dtype=fx.Int32, mask=ok))
            wbits = fx.Int32(buffer_ops.buffer_load(twr, idx, vec_width=1, dtype=fx.Int32, mask=ok))
            llvm.StoreOp(_raw(eid), _lds_ptr(ids_lds, r * 4), alignment=4)

        def load_row(token, live):
            res = []
            for p in range_constexpr(passes):
                c = tx + p * pw
                msk = live & (c < chunks)
                if const_expr(quant_in):
                    for h in range_constexpr(2):
                        res.append(Vec(buffer_ops.buffer_load(xr, (token * H + c * 16) // 2 + 4 * h, vec_width=4,
                                                              dtype=fx.Int32, mask=msk)))
                else:
                    res.append(Vec(buffer_ops.buffer_load(xr, (token * H + c * 16) // 4, vec_width=4, dtype=fx.Int32,
                                                          mask=msk)))
            return res

        per_row = 2 if quant_in else 1
        cur0 = load_row(tok0, (ntok > 0) & (tx < pw))
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if tx >= pw:
            valid = ok & (eid >= 0) & (eid < epr * world)
            if valid:
                dest = eid // epr
                le = eid - dest * epr
                pos = _atomic_sys_add(_sel(ctls, dest) + (CTL_CNT + (par * 64 + le) * CNT_STRIDE), 1)
                rec = (fx.Int64(fx.Uint32(wbits)) << 32) | fx.Int64((me * TM + tok0 + tt) | (k << 24))
                _store64_sys(_sel(pools, dest) + layout["meta"] + (fx.Int64(le) * (world * TM) + fx.Int64(pos)) * 8,
                             rec)
            if const_expr(shared):
                if ok & (k == 0):
                    rec_s = (fx.Int64(0x3F800000) << 32) | fx.Int64((me * TM + tok0 + tt) | (TOPK << 24))
                    _store64_sys(_sel(pools, me) + layout["meta"]
                                 + (fx.Int64(epr) * (world * TM) + fx.Int64(tok0 + tt)) * 8, rec_s)
        if tx < pw:
            cur = cur0
            for i in range_constexpr(max_tok):
                token = tok0 + i
                nxt = load_row(token + 1, (ntok > i + 1) & (tx < pw)) if i + 1 < max_tok else None
                if i < ntok:
                    ids = [_uniform(fx.Int32(llvm.load(T.i32, _lds_ptr(ids_lds, (i * TOPK + kk) * 4), alignment=4)))
                           for kk in range_constexpr(TOPK)]
                    vld = [(ids[kk] >= 0) & (ids[kk] < epr * world) for kk in range_constexpr(TOPK)]
                    dst = [vld[kk].select(ids[kk] // epr, fx.Int32(0)) for kk in range_constexpr(TOPK)]
                    if const_expr(shared):  # the shared expert's copy of the row, here
                        vld.append(fx.Boolean(True))
                        dst.append(me)
                    held = []
                    for p in range_constexpr(passes):
                        c = tx + p * pw
                        okc = c < chunks
                        if const_expr(quant_in):
                            v = []
                            for h in range_constexpr(2):
                                for j in range_constexpr(4):
                                    dw = fx.Int32(cur[p * per_row + h][j])
                                    v += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
                            amax = fx.math.absf(v[0])
                            for j in range_constexpr(1, 16):
                                z = fx.math.absf(v[j])
                                amax = (amax > z).select(amax, z)
                            z = amax.shuffle_xor(1, 64)
                            amax = (amax > z).select(amax, z)
                            e = _e8m0(amax)
                            scale = (e << 23).bitcast(fx.Float32)
                            w = [_fp8(_fp8(fx.Int32(0), v[4 * q], v[4 * q + 1], scale, False), v[4 * q + 2],
                                      v[4 * q + 3], scale, True) for q in range_constexpr(4)]
                            code = Vec.from_elements(w, fx.Int32)
                            e1, e2, e3 = e.shuffle_xor(2, 64), e.shuffle_xor(4, 64), e.shuffle_xor(6, 64)
                            word = (e & 255) | ((e1 & 255) << 8) | ((e2 & 255) << 16) | ((e3 & 255) << 24)
                        else:
                            code = cur[p]
                            word = fx.Int32(buffer_ops.buffer_load(xsr, token * (H // 128) + c // 8, vec_width=1,
                                                                   dtype=fx.Int32, mask=okc & (tx % 8 == 0)))
                        held.append((c, okc, code, word))
                    row = me * TM + token
                    for kk in range_constexpr(TOPK + shared):
                        dup = fx.Boolean(False)
                        for j in range_constexpr(kk):
                            dup = dup | (vld[j] & (dst[j] == dst[kk]))
                        go = vld[kk] & ~dup
                        if go:
                            dbase = _sel(pools, dst[kk])
                            rxr = buffer_ops.create_buffer_resource_from_addr(dbase + layout["rx"],
                                                                              num_records_bytes=world * TM * H)
                            rsr = buffer_ops.create_buffer_resource_from_addr(dbase + layout["rxs"],
                                                                              num_records_bytes=world * TM * (H // 32))
                            for c, okc, code, word in held:
                                buffer_ops.buffer_store(code, rxr, (row * H + c * 16) // 4, mask=okc, cache_modifier=SYS)
                                buffer_ops.buffer_store(word, rsr, row * (H // 128) + c // 8, mask=okc & (tx % 8 == 0),
                                                        cache_modifier=SYS)
                if i + 1 < max_tok:
                    cur = nxt
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        if tx == 0:
            last = fx.Int32(0)
            old = _atomic_agent(llvm.AtomicBinOp.add, loc + (LOC_ARR_G + 16 * (bid % ARRIVE_GROUPS)) * 4, 1)
            if old == nd // ARRIVE_GROUPS - 1:
                old2 = _atomic_agent(llvm.AtomicBinOp.add, loc + LOC_ARR * 4, 1)
                last = (old2 == ARRIVE_GROUPS - 1).select(fx.Int32(1), fx.Int32(0))
            llvm.StoreOp(_raw(last), _lds_ptr(base, 520), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if fx.Int32(llvm.load(T.i32, _lds_ptr(base, 520), alignment=4)) == 1:
            if tx < world:
                _store32_sys(_sel(ctls, tx) + (CTL_ARRIVE + 64 * me), ep + 1)
            if tx < ARRIVE_GROUPS:
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + (LOC_ARR_G + 16 * tx) * 4, 0)
            if tx == 0:
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + LOC_ARR * 4, 0)

    return dispatch


@functools.cache
@launcher
def compile_fused(*, world, epr, nd, nw, bm, kw, pf1, ni, nb1, tn2, pf2, nb2, hot, nwv, quant_in=True, shared=False,
                  smode="table"):
    """One persistent launch of ``nw`` workgroups: dispatch (the first ``nd`` of them), GEMM1, GEMM2, combine.
    ``shared``: the shared expert (FP8 weights ``SW13`` / ``SWS13`` / ``SW2`` / ``SWS2``) runs on this rank's own
    tokens as local expert ``epr``, its output summed last into every token. ``smode``: where its tiles run:
    "table", the last expert of the block table (after the routed experts' tiles); "early", its own queue while the
    peers' rows arrive (few rows: the arrival wait outlasts its tiles)."""
    assert smode in ("table", "early")
    early = shared and smode == "early"
    nt = 64 * nwv
    g1, tn1, lds1 = _gemm1_tile(world=world, epr=epr, kw=kw, pf=pf1, bm=bm, ni=ni, nbuf=nb1, nwv=nwv, hot=hot,
                                shared=shared)
    c1 = I // tn1
    g2, lds2 = _gemm2_tile(world=world, epr=epr, tn=tn2, bm=bm, pf=pf2, nbuf=nb2, signal=c1, hot=hot, nwv=nwv,
                           shared=shared)
    if shared:
        # FP8 weight operands take twice the registers: the 8-wave tiers (256 registers per wave, half of them
        # GEMM1's accumulators) prefetch fewer K steps of them, or the launch spills
        pf1s, pf2s = (min(pf1, SHARED_PF[0]), min(pf2, SHARED_PF[1])) if nwv == 8 else (pf1, pf2)
        g1s, _, _ = _gemm1_tile(world=world, epr=epr, kw=kw, pf=pf1s, bm=bm, ni=ni, nbuf=nb1, nwv=nwv, hot=hot,
                                w8=True, shared=True)
        g2s, _ = _gemm2_tile(world=world, epr=epr, tn=tn2, bm=bm, pf=pf2s, nbuf=nb2, signal=c1, hot=hot, nwv=nwv,
                             w8=True, shared=True)
    c2 = H // tn2
    dispatch = _dispatch_phase(world=world, epr=epr, nd=nd, nt=nt, quant_in=quant_in, shared=shared)
    red = _reduce_tile(world=world, epr=epr, shared=shared)
    layout = pool_layout(world, epr, shared)
    SHARED_MB0 = max_blocks(world, bm, epr)  # the shared expert's first block index (past every routed block)
    assert epr + shared <= NE_MAX and nd <= nw and nd % ARRIVE_GROUPS == 0
    lds = max(lds1, lds2)
    name = (f"moe_fused_ep{world}x{epr}_a8w4_h5120_i2304_bm{bm}_g1_tn{tn1}_kw{kw}_pf{pf1}_r{nb1}_g2_tn{tn2}_pf{pf2}_r{nb2}"
            f"_nd{nd}_nw{nw}_w{nwv}" + ("" if quant_in else "_fp8in") + (f"_sh8{smode[0]}" if shared else ""))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds + PLAN_BYTES, 16]

    @flyc.kernel(name=name, known_block_size=[nt, 1, 1])
    def kernel(X: fx.Tensor, XS: fx.Tensor, TID: fx.Tensor, TW: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor,
               Q: fx.Tensor, S: fx.Tensor, W2: fx.Tensor, WS2: fx.Tensor, OUT: fx.Tensor, LOC: fx.Tensor,
               READY: fx.Tensor, SW13: fx.Tensor, SWS13: fx.Tensor, SW2: fx.Tensor, SWS2: fx.Tensor,
               me: fx.Int32, m: fx.Int32, rows: fx.Int32,
               p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64,
               p7: fx.Int64, c0: fx.Int64, c1_: fx.Int64, c2_: fx.Int64, c3: fx.Int64, c4: fx.Int64, c5: fx.Int64,
               c6: fx.Int64, c7: fx.Int64):
        pools = [p0, p1, p2, p3, p4, p5, p6, p7][:world]
        ctls = [c0, c1_, c2_, c3, c4, c5, c6, c7][:world]
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        plan = base + lds
        tx = fx.thread_idx.x
        lane, wave = tx % 64, fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        bid = fx.Int32(fx.block_idx.x)
        loc = _tensor_addr(LOC)
        ready = _tensor_addr(READY)
        pool = _sel(pools, me)
        ctl = _sel(ctls, me)
        xcd = _xcc_id()
        qh = loc + (LOC_QH + 16 * xcd) * 4
        done = loc + LOC_DONE * 4
        ep = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(LOC[LOC_EP]))))
        par = ep & 1
        _trace(loc, bid, 0)
        if bid < nd:
            dispatch(plan, bid, me, m, ep, par, X, XS, TID, TW, pools, ctls, loc)
        _trace(loc, bid, 1)
        def pop():
            """Thread 0: the next work item. Items [0, nw) come from the queue of this XCD (``8 k + xcd``), the later
            ones from one global queue: the first wave of pops does not contend on one word, and a workgroup that
            has started never waits for an item that no running workgroup can take."""
            it = xcd + XCDS * _atomic_agent(llvm.AtomicBinOp.add, qh, 1)
            if it >= nw:
                it = nw + _atomic_agent(llvm.AtomicBinOp.add, loc + LOC_QG * 4, 1)
            return it

        if const_expr(early):
            # The shared expert runs on this rank's own rows: once this rank's dispatch has arrived here (its own
            # arrival flag), its GEMM1 then GEMM2 tiles come from their own queue while the peers' rows arrive.
            # Its blocks sit past the routed blocks' bound in the ready counters and the GEMM1 scratch.
            if wave == 0:
                own = _load_sys(ctl + CTL_ARRIVE + me * 64)
                while (own - (ep + 1)) < 0:
                    fx.rocdl.s_sleep(1)
                    own = _load_sys(ctl + CTL_ARRIVE + me * 64)
            nsb = (m + (bm - 1)) // bm
            ns1 = nsb * c1
            nst = ns1 + nsb * c2
            if tx == 0:
                llvm.StoreOp(_raw(_atomic_agent(llvm.AtomicBinOp.add, loc + LOC_QS * 4, 1)), _lds_ptr(plan, 524),
                             alignment=4)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            sitem = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(llvm.load(T.i32, _lds_ptr(plan, 524),
                                                                                       alignment=4)))))
            s_meta = pool + layout["meta"]
            while sitem < nst:
                snxt = fx.Int32(0)
                if tx == 0:
                    snxt = _atomic_agent(llvm.AtomicBinOp.add, loc + LOC_QS * 4, 1)
                s1 = sitem < ns1
                sj = s1.select(sitem, sitem - ns1)
                sper = s1.select(fx.Int32(c1), fx.Int32(c2))
                sb = sj // sper
                snb = sj - sb * sper
                smulti = nsb > 1
                if s1:
                    g1s(base, SHARED_MB0 + sb, snb, fx.Int32(epr), sb, nsb, m, smulti, pool + layout["rx"],
                        pool + layout["rxs"], s_meta, SW13, SWS13, Q, S, rows, ready)
                else:
                    g2s(base, SHARED_MB0 + sb, snb, fx.Int32(epr), sb, nsb, m, smulti, s_meta, Q, S, SW2, SWS2, pools,
                        rows, ready, done, fx.Int32(0), ctls, me)
                fx.gpu.barrier()
                if tx == 0:
                    llvm.StoreOp(_raw(snxt), _lds_ptr(plan, 524), alignment=4)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                sitem = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(llvm.load(T.i32, _lds_ptr(plan, 524),
                                                                                           alignment=4)))))
        first = fx.Int32(0)
        if tx == 0:
            first = pop()
        if wave == 0:
            got = (lane < world).select(_load_sys(ctl + CTL_ARRIVE + lane * 64), ep + 1)
            while fx.rocdl.ballot(T.i64, (got - (ep + 1)) < 0) != 0:  # wrap-safe: the epoch counts every call
                fx.rocdl.s_sleep(1)
                got = (lane < world).select(_load_sys(ctl + CTL_ARRIVE + lane * 64), ep + 1)
        fx.gpu.barrier()
        _trace(loc, bid, 2)
        if wave == 0:
            c = (lane < epr).select(_load_sys(ctl + CTL_CNT + (par * 64 + lane) * CNT_STRIDE), fx.Int32(0))
            if const_expr(shared and not early):
                c = (lane == epr).select(m, c)
            blocks = (c + (bm - 1)) // bm
            end = _wave_incl_scan(blocks)
            llvm.StoreOp(_raw(c), _lds_ptr(plan, lane * 4), alignment=4)
            llvm.StoreOp(_raw(end), _lds_ptr(plan, 256 + lane * 4), alignment=4)
        if tx == 0:
            llvm.StoreOp(_raw(first), _lds_ptr(plan, 512), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()

        def plan_word(i):
            return fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(llvm.load(T.i32, _lds_ptr(plan, i * 4),
                                                                                    alignment=4)))))

        nblk = plan_word(64 + 63)
        n1 = nblk * c1
        total = n1 + nblk * c2
        meta = pool + layout["meta"]
        rx = pool + layout["rx"]
        rxs = pool + layout["rxs"]
        _trace(loc, bid, 3)

        if const_expr(shared):
            # the plan's credit: done lands on DONE_TARGET with the last of the routed and shared blocks
            if (bid == 0) & (tx == 0):
                nall = nblk + ((m + (bm - 1)) // bm if early else 0)  # the table holds the shared blocks otherwise
                old = _atomic_agent(llvm.AtomicBinOp.add, done, DONE_TARGET - nall)
                if old == nall:
                    for r in range_constexpr(world):
                        _atomic_sys_add(ctls[r] + (CTL_FIN + 64 * me), 1)
        else:
            if (nblk == 0) & (bid == 0):
                if tx < world:
                        _atomic_sys_add(_sel(ctls, tx) + (CTL_FIN + 64 * me), 1)

        item = plan_word(128)
        tg1 = fx.Int64(0)
        tg2 = fx.Int64(0)
        while item < total:
            nxt = fx.Int32(0)
            if tx == 0:
                nxt = pop()
            is1 = item < n1
            jj = is1.select(item, item - n1)
            per = is1.select(fx.Int32(c1), fx.Int32(c2))
            mb = jj // per
            nbt = jj - mb * per
            e = fx.Int32(0)
            for sh in range_constexpr(5, -1, -1):
                cand = e + (1 << sh)
                e = ((cand <= epr) & (plan_word(64 + cand - 1) <= mb)).select(cand, e)
            fb = (e == 0).select(fx.Int32(0), plan_word(64 + (e > 0).select(e - 1, fx.Int32(0))))
            # block b of an expert with nbe blocks takes records b, b + nbe, ...: records arrive clustered by source
            # rank, so a contiguous split sends a hot expert's GEMM2 returns over one or two links at a time
            j0 = mb - fb
            js = plan_word(64 + e) - fb
            cnt = plan_word(e)
            multi = (plan_word(64 + e) - fb) > 1
            if const_expr(TRACE):
                t_a = _rt()
            if const_expr(shared and not early):
                sh = e == epr
                if is1:
                    if sh:
                        g1s(base, mb, nbt, e, j0, js, cnt, multi, rx, rxs, meta, SW13, SWS13, Q, S, rows, ready)
                    else:
                        g1(base, mb, nbt, e, j0, js, cnt, multi, rx, rxs, meta, W13, WS13, Q, S, rows, ready)
                else:
                    if sh:
                        g2s(base, mb, nbt, e, j0, js, cnt, multi, meta, Q, S, SW2, SWS2, pools, rows, ready, done,
                            nblk, ctls, me)
                    else:
                        g2(base, mb, nbt, e, j0, js, cnt, multi, meta, Q, S, W2, WS2, pools, rows, ready, done, nblk,
                           ctls, me)
            else:
                if is1:
                    g1(base, mb, nbt, e, j0, js, cnt, multi, rx, rxs, meta, W13, WS13, Q, S, rows, ready)
                else:
                    g2(base, mb, nbt, e, j0, js, cnt, multi, meta, Q, S, W2, WS2, pools, rows, ready, done, nblk,
                       ctls, me)
            fx.gpu.barrier()
            if const_expr(TRACE):
                t_b = _rt()
                if is1:
                    tg1 = tg1 + (t_b - t_a)
                else:
                    tg2 = tg2 + (t_b - t_a)
            if tx == 0:
                llvm.StoreOp(_raw(nxt), _lds_ptr(plan, 512), alignment=4)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            item = plan_word(128)

        _trace(loc, bid, 4)
        if const_expr(TRACE):
            if tx == 0:
                fx.generic_store(_gptr(loc + (4096 + bid * TRACE_WORDS + 16) * 4, fx.Int64, 8), tg1)
                fx.generic_store(_gptr(loc + (4096 + bid * TRACE_WORDS + 18) * 4, fx.Int64, 8), tg2)
        if tx < world:
            got = _load_sys(ctl + CTL_FIN + tx * 64)
            while (got - (ep + 1)) < 0:
                fx.rocdl.s_sleep(1)
                got = _load_sys(ctl + CTL_FIN + tx * 64)
        fx.gpu.barrier()
        _trace(loc, bid, 5)
        for t in range(bid, m * REDUCE_SPLIT, fx.Int32(nw)):
            red(t // REDUCE_SPLIT, t % REDUCE_SPLIT, TID, pool + layout["slots"], OUT, m)
        _trace(loc, bid, 6)

        fx.gpu.barrier()
        if tx == 0:
            last = fx.Int32(0)
            old = _atomic_agent(llvm.AtomicBinOp.add, loc + (LOC_RETIRE_G + 16 * (bid % RETIRE_GROUPS)) * 4, 1)
            if old == nw // RETIRE_GROUPS - 1:
                old2 = _atomic_agent(llvm.AtomicBinOp.add, loc + LOC_RETIRE * 4, 1)
                last = (old2 == RETIRE_GROUPS - 1).select(fx.Int32(1), fx.Int32(0))
            llvm.StoreOp(_raw(last), _lds_ptr(plan, 516), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if plan_word(129) == 1:
            if tx < epr:
                _store32_sys(ctl + CTL_CNT + (par * 64 + tx) * CNT_STRIDE, 0)
            if tx < RETIRE_GROUPS:
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + (LOC_RETIRE_G + 16 * tx) * 4, 0)
            if const_expr(early):
                if tx == 0:
                    _atomic_agent(llvm.AtomicBinOp.xchg, loc + LOC_QS * 4, 0)
            if tx < XCDS:
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + (LOC_QH + 16 * tx) * 4, 0)
            if tx == 0:
                _atomic_agent(llvm.AtomicBinOp.xchg, done, 0)
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + LOC_RETIRE * 4, 0)
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + LOC_QG * 4, 0)
                _atomic_agent(llvm.AtomicBinOp.add, loc + LOC_EP * 4, 1)

    @flyc.jit
    def launch(X: fx.Tensor, XS: fx.Tensor, TID: fx.Tensor, TW: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor,
               Q: fx.Tensor, S: fx.Tensor, W2: fx.Tensor, WS2: fx.Tensor, OUT: fx.Tensor, LOC: fx.Tensor,
               READY: fx.Tensor, SW13: fx.Tensor, SWS13: fx.Tensor, SW2: fx.Tensor, SWS2: fx.Tensor,
               me: fx.Int32, m: fx.Int32, rows: fx.Int32,
               p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64,
               p7: fx.Int64, c0: fx.Int64, c1_: fx.Int64, c2_: fx.Int64, c3: fx.Int64, c4: fx.Int64, c5: fx.Int64,
               c6: fx.Int64, c7: fx.Int64, stream: fx.Stream):
        kernel(X, XS, TID, TW, W13, WS13, Q, S, W2, WS2, OUT, LOC, READY, SW13, SWS13, SW2, SWS2, me, m, rows,
               p0, p1, p2, p3, p4, p5, p6, p7, c0, c1_, c2_, c3, c4, c5, c6, c7).launch(grid=(nw, 1, 1), block=(nt, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
