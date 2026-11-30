# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash `wq_b` MXFP8 GEMM (N=32768, K=1280) for MI355X (gfx950).

out[M, N] (bf16) = (x * 2^(x_scale-127)) @ (w * 2^(w_scale-127))^T, fp32 accumulate.

Weight-stationary FlyDSL kernel: 256 CTAs (one per CU), CTA b owns output
columns [128 b, 128 b + 128); wave w of its 4 waves owns 32 of them and keeps
their whole K = 1280 weight slice (160 VGPRs) in registers, read from HBM
exactly once.  M is processed in row chunks: the first chunk's K loop streams
the weight in; every later chunk reuses the registers, and the previous
chunk's bf16 store overlaps it.  The MFMA runs swapped (weight = MFMA A,
activation = MFMA B), so a lane's 4 accumulator rows are 4 consecutive output
columns of one token row: 8-byte stores.

Operands are production's (`RocmDotScaledMxfp8LinearKernel` with AITER):
x e4m3 [M, K] + x_scale uint8/e8m0 [M, K/32] row-major; weight
`shuffle_weight(w, (16, 16))` e4m3 [N, K] + w_scale uint8/e8m0 [N/32, K/32].

`run_rope` (_FALLBACK_M < M <= MAX_M) writes the e4m3 query of amd_kernels'
`rope_fp8_kv_insert` on this bf16 output instead, bit for bit: the epilogue
rounds to bf16, applies the GPT-J RoPE of dims 448..511 (cos | sin DMA'd into
LDS by position during the K loop), scales and converts like that kernel.
"""

import functools

import torch

N = 32768
K = 1280
# Above 384 rows AITER's tuned GEMM is faster (M=400: 25.5 vs 28.4 us cold,
# M=512: 28.7 vs 33.0), so callers fall back there.
MAX_M = 384

_KB = K // 128  # 128-K MFMA steps
# M <= _FALLBACK_M runs production's AITER GEMM on the same tensors: there the
# weight stream is the whole cost and AITER's small-M tiles reach the HBM floor.
_FALLBACK_M = 128
_SINGLE = (144, 160, 176, 192)


def _plan(M: int):
    """(PLAN, NMT, NW, RING, DB): row chunks of a CTA row tile with start lags
    (see launch), number of row tiles, waves per CTA (CTA width 32 NW columns),
    A ring slots, weight prefetch distance (<= RING - 2 keeps the in-order vmcnt
    wait for A(s) off later weight loads).

    M <= 192: one row tile, 4 waves x 32 columns, 256 CTAs.  Larger M: row
    tiles of <= 192 rows x 256 columns, 8 waves (2 per SIMD), 128 CTAs per row
    tile; the two row tiles of a column tile share an XCD (weight read once)."""
    if M <= _SINGLE[-1]:
        rows = next(r for r in _SINGLE if M <= r)
        return f"{rows}@0", 1, 4, 4, 2
    nmt = -(-M // 192)
    return f"{-(-M // (16 * nmt)) * 16}@0", nmt, 8, 4, 1


def _take(q: list, n: int) -> list:
    """Pop the next n ops (None = asyncmark, free) off q, plus any marks after them."""
    out = []
    while q and (n > 0 or q[0] is None):
        op = q.pop(0)
        n -= op is not None
        out.append(op)
    return out


@functools.cache
def _launcher():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
    from flydsl.expr.typing import BFloat16, Constexpr, Int8, Int32, T
    from flydsl.expr.typing import Vector as Vec

    _CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)

    def _iv(v):
        return v.ir_value() if hasattr(v, "ir_value") else v

    def _rsrc(addr_i64, nbytes):
        ptr_type = fx.PointerType.get(T.i8, fx.AddressSpace.Generic, 1)
        base_ptr = fx.to_llvm_ptr(fx.inttoptr(ptr_type, _iv(addr_i64)))
        return fx.rocdl.make_buffer_rsrc(
            ir.Type.parse("!llvm.ptr<8>"),
            base_ptr,
            fx.Int16(0).ir_value(),
            fx.Int64(nbytes).ir_value(),
            fx.Int32(_CDNA_BUF_FLAGS).ir_value(),
        )

    def _aux0(v=0):
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), v)

    def _bload(rsrc, voff, soff, n, aux=0):
        return Vec(
            rocdl.raw_ptr_buffer_load(
                T.vec(n, T.i32) if n > 1 else T.i32,
                rsrc,
                _iv(fx.Int32(voff)),
                _iv(fx.Int32(soff)),
                aux=aux,
            )
        )

    from flydsl._mlir.dialects import arith as _arith
    from flydsl._mlir.dialects import llvm as _llvm

    # rope_fp8_kv_insert's (amd_kernels) clamp and e4m3 conversion, verbatim.
    def _maxnum(a, b):
        return fx.Float32(_arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b)).result)

    def _minnum(a, b):
        return fx.Float32(_arith.MinNumFOp(fx.as_ir_value(a), fx.as_ir_value(b)).result)

    def _cvt_pk_fp8(old, a, b, hi: bool):
        v2i16 = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
        res = _llvm.call_intrinsic(
            v2i16,
            "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
            [
                _llvm.bitcast(v2i16, fx.as_ir_value(old)),
                fx.as_ir_value(a),
                fx.as_ir_value(b),
                fx.as_ir_value(fx.Float32(1.0)),
                fx.Boolean(hi).ir_value(),
            ],
            [],
            [],
        )
        return fx.Int32(_llvm.bitcast(T.i32, res))

    def _codes(y):
        lo = _cvt_pk_fp8(_cvt_pk_fp8(fx.Int32(0), y[0], y[1], False), y[2], y[3], True)
        hi = _cvt_pk_fp8(_cvt_pk_fp8(fx.Int32(0), y[4], y[5], False), y[6], y[7], True)
        return [lo, hi]

    def _knob(abl, name):
        """Integer knob 'name<N>' from the ABL token set (0 if absent)."""
        for a in abl:
            if a.startswith(name) and a[len(name):].isdigit():
                return int(a[len(name):])
        return 0

    @flyc.jit
    def launch(
        arg_out: fx.Pointer,
        arg_x: fx.Pointer,
        arg_w: fx.Pointer,
        arg_xs: fx.Pointer,
        arg_ws: fx.Pointer,
        i32_m: fx.Int32,
        arg_pos: fx.Pointer,
        arg_cs: fx.Pointer,
        arg_qsi: fx.Pointer,
        i32_csr: fx.Int32,
        stream: fx.Stream,
        PLAN: Constexpr[str],
        NMT: Constexpr[int],
        NW: Constexpr[int],
        RING: Constexpr[int],
        DB: Constexpr[int],
        LA_: Constexpr[int],
        ABL: Constexpr[str] = "",
        ROPE: Constexpr[int] = 0,
    ):
        # PLAN "rows@lag,...": row chunk c (rows in order) runs its K step kb at
        # time lag_c + kb; steps of one time run in chunk order.  Chunk 0 has lag
        # 0 and streams the weight in; later chunks reuse the resident weight.
        plan = [tuple(int(v) for v in p.split("@")) for p in PLAN.split(",")]
        chunks = [r for r, _ in plan]
        lags = [g for _, g in plan]
        assert lags[0] == 0 and all(r % 16 == 0 for r in chunks)
        steps = sorted((lags[c] + kb, c, kb) for c in range(len(chunks)) for kb in range(_KB))
        rows_total = sum(chunks)  # rows per CTA row tile
        TPB = NW * 64
        SLOT = max(chunks) * 128  # A bytes per K step
        SC_ROW = 48  # LDS x_scale panel row: 40 bytes + pad (16-B aligned rows)
        SC_DW = rows_total * (SC_ROW // 4)
        SC_PASS = -(-SC_DW // TPB)
        PANEL = SC_PASS * TPB * 4
        A_BYTES = SLOT * RING
        # ROPE: the e4m3 query of rope_fp8_kv_insert instead of the bf16 output.
        # Each of the two waves owning a head's RoPE dims 448..511 DMAs the cos |
        # sin of its rows into LDS early ([wave][16-row tile][cos | sin][lane]
        # 16 B, 1 KB per tile half).
        NMI = rows_total // 16
        # + per RoPE wave its rows' positions (low dwords), 1 KB.
        CS_BYTES = 2 * NMI * 2 * 1024 + 2 * 1024 if ROPE else 16
        assert A_BYTES + PANEL + CS_BYTES <= 160 * 1024
        S_TOTAL = len(steps)
        assert not ROPE or (len(chunks) == 1 and S_TOTAL > 3 and "noremap" not in ABL)
        # Step e's sync (LA units before step e - 1 ends) must follow step e - 2's MFMAs.
        LA = min(LA_, min(chunks) // 16)

        @fx.struct
        class Shared:
            a: fx.Array[Int8, A_BYTES, 16]
            s: fx.Array[Int8, PANEL, 16]
            c: fx.Array[Int8, CS_BYTES, 16]

        kname = (
            "dsv41_wq_b_"
            + PLAN.replace("@", "l").replace(",", "_")
            + f"_t{NMT}_w{NW}_r{RING}_db{DB}_la{LA}"
            + ("_abl_" + ABL.replace(",", "_") if ABL else "")
            + ("_rope" if ROPE else "")
        )
        abl = set(ABL.split(",")) if ABL else set()

        @flyc.kernel(name=kname)
        def kern(
            a_out: fx.Int64,
            a_x: fx.Int64,
            a_w: fx.Int64,
            a_xs: fx.Int64,
            a_ws: fx.Int64,
            m: fx.Int32,
            a_pos: fx.Int64,
            a_cs: fx.Int64,
            a_qsi: fx.Int64,
            csr: fx.Int32,
        ):
            tid = fx.Int32(fx.thread_idx.x)
            bid = fx.Int32(fx.block_idx.x)
            bm = fx.Int32(fx.block_idx.y)
            wave = fx.Int32(rocdl.readfirstlane(T.i32, _iv(tid // 64)))
            lane = tid % 64
            lc = lane % 16  # MFMA column (token row) / A-operand row
            lg = lane // 16  # 32-K group
            n0 = bid * (NW * 32) + wave * 32  # this wave's first output column
            m0 = bm * rows_total  # this CTA's first row
            rows_left = m - m0
            rows_left = (rows_left > 0).select(rows_left, fx.Int32(0))
            OB = 1 if ROPE else 2  # output bytes per element
            out_rec = fx.Int64(rows_left) * (N * OB) - fx.Int64(n0) * OB
            out_rec = (out_rec > 0).select(out_rec, fx.Int64(0))

            # ---- buffers (bounded to this tile's rows: rows past M read 0 and
            # are not stored)
            rs_w = _rsrc(fx.Int64(a_w) + fx.Int64(n0) * K, 32 * K)
            rs_ws = _rsrc(fx.Int64(a_ws) + fx.Int64(n0 // 32) * (K // 32), K // 32)
            rs_out = _rsrc(fx.Int64(a_out) + fx.Int64(m0) * (N * OB) + fx.Int64(n0) * OB, out_rec)
            _i8g = fx.PointerType.get(T.i8, address_space=fx.AddressSpace.Global, alignment=16)
            x_flat = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(_i8g, fx.Int64(a_x) + fx.Int64(m0) * K), fx.make_layout(1 << 30, 1)
                        )
                    ),
                    max_size=False,
                    num_records_bytes=fx.Int64(rows_left) * K,
                ),
                fx.make_layout(1, 1),
            )
            _i8g4 = fx.PointerType.get(T.i8, address_space=fx.AddressSpace.Global, alignment=4)
            xs_flat = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(_i8g4, fx.Int64(a_xs) + fx.Int64(m0) * (K // 32)),
                            fx.make_layout(1 << 30, 1),
                        )
                    ),
                    max_size=False,
                    num_records_bytes=fx.Int64(rows_left) * (K // 32),
                ),
                fx.make_layout(1, 1),
            )

            lds = fx.SharedAllocator().allocate(Shared).peek()
            _i8s = fx.PointerType.get(Int8.ir_type, fx.AddressSpace.Shared, 512)
            sA_i8 = fx.recast_iter(_i8s, lds.a.ptr)
            sA_i32 = fx.recast_iter(Int32, lds.a.ptr)
            sS_i8 = fx.recast_iter(_i8s, lds.s.ptr)
            sS_i32 = fx.recast_iter(Int32, lds.s.ptr)
            sC_i8 = fx.recast_iter(_i8s, lds.c.ptr)
            sC_i32 = fx.recast_iter(Int32, lds.c.ptr)
            dma128 = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
            dma32 = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS32b(), 32)
            rd128 = fx.make_copy_atom(fx.UniversalCopy128b(), Int32)
            rd64 = fx.make_copy_atom(fx.UniversalCopy64b(), Int32)

            # ---- x_scale panel: LDS dword q = row * 12 + j holds x_scale dword
            # (row, min(j, 9)); rows past M read 0.
            def dma_scale_panel():
                for i in range_constexpr(SC_PASS):
                    q = i * TPB + tid
                    row = q // 12
                    j = q % 12
                    j = (j < 10).select(j, fx.Int32(9))
                    gbyte = row * (K // 32) + j * 4
                    off = rocdl.readfirstlane(T.i32, _iv(i * TPB * 4 + wave * 256))
                    dst = fx.make_view(fx.add_offset(sS_i8, off), fx.make_layout(1, 1))
                    fx.copy(dma32, fx.slice(xs_flat, (None, gbyte)), dst)

            # ---- A (activation) K-step tile -> ring slot, row r's 16-B block b
            # stored at block b ^ (r // 2 % 8): the 16 lanes of a ds_read_b128
            # cycle (rows r..r+15, one block) cover all 64 banks.  One op per
            # 4 KB round.
            def dma_a_ops(s):
                _, c, kb = steps[s]
                if const_expr("noa" in abl and s >= RING):
                    return []
                rows = chunks[c]
                r0 = sum(chunks[:c])
                slot = s % RING

                RB = TPB * 16  # bytes per round

                def round_op(i):
                    def op():
                        row = i * (TPB // 8) + tid // 8
                        col = (tid % 8) ^ ((row // 2) % 8)
                        gbyte = (r0 + row) * K + kb * 128 + col * 16
                        if const_expr("krot" in abl):  # timing probe only: wrong results
                            gbyte = (r0 + row) * K + ((bid + kb) % _KB) * 128 + col * 16
                        off = rocdl.readfirstlane(T.i32, _iv(slot * SLOT + i * RB + wave * 1024))
                        dst = fx.make_view(fx.add_offset(sA_i8, off), fx.make_layout(1, 1))
                        if const_expr((i + 1) * RB <= rows * 128):
                            fx.copy(dma128, fx.slice(x_flat, (None, gbyte)), dst)
                        else:
                            # Partial round: the first (rows * 128 - i RB) / 1 KB waves.
                            if wave < (rows * 128 - i * RB) // 1024:
                                fx.copy(dma128, fx.slice(x_flat, (None, gbyte)), dst)

                    return op

                return [round_op(i) for i in range(-(-rows * 128 // RB))]

            def dma_a(s):
                for op in dma_a_ops(s):
                    op()

            # ---- weight (MFMA A operand), preshuffled (16, 16): 16-row block,
            # [K/32][2][16 rows][16 B]; lane (row lc, group lg) reads K bytes
            # 16 lg + [0, 16) (lo) and 64 + 16 lg + [0, 16) (hi) of a 128-K step.
            # MFMA row r of tile t is wave column 8 (r // 4) + 4 t + r % 4, so a
            # lane's accumulators of tiles 0 and 1 are 8 consecutive columns.
            def _w_lane(t):
                nl = (lc // 4) * 8 + t * 4 + lc % 4
                if const_expr("noremap" in abl):
                    nl = t * 16 + lc
                return (nl // 16) * (16 * K) + lg * 256 + (nl % 16) * 16

            w_lane = [_w_lane(t) for t in range(2)]

            def load_w_t(kb, t):
                if const_expr("nob" in abl):
                    kb = 0
                lo = _bload(rs_w, w_lane[t], kb * 2048, 4, _knob(abl, "baux"))
                hi = _bload(rs_w, w_lane[t], kb * 2048 + 1024, 4, _knob(abl, "baux"))
                return lo.shuffle(hi, list(range(8)))

            def load_w(kb):
                return [load_w_t(kb, t) for t in range(2)]

            # Scale words: byte b of word j = 32-K group lg of K step 4 j + b.
            sel_lo = fx.Int32(0x0C0C0400) + lg * 0x101

            def pack_scales(d):
                words = []
                for j in range_constexpr(3):
                    p01 = fx.Int32(rocdl.perm_b32(_iv(d[4 * j + 1]), _iv(d[4 * j]), _iv(sel_lo)))
                    if const_expr(4 * j + 2 < _KB):
                        p23 = fx.Int32(rocdl.perm_b32(_iv(d[4 * j + 3]), _iv(d[4 * j + 2]), _iv(sel_lo)))
                        p01 = fx.Int32(rocdl.perm_b32(_iv(p23), _iv(p01), _iv(fx.Int32(0x05040100))))
                    words.append(p01)
                return words

            def load_ws():
                d0 = _bload(rs_ws, 0, 0, 4)
                d1 = _bload(rs_ws, 0, 16, 4)
                d2 = _bload(rs_ws, 0, 32, 2)
                d = [d0[i] for i in range(4)] + [d1[i] for i in range(4)] + [d2[i] for i in range(2)]
                return d

            rd32 = fx.make_copy_atom(fx.UniversalCopy32b(), Int32)
            xs_shift = lg * 8

            def read_xs(c, mi, kb):
                """x_scale of this lane's row, K step kb, 32-K group lg, in byte 0."""
                off = (sum(chunks[:c]) + mi * 16 + lc) * (SC_ROW // 4) + kb
                t = fx.make_rmem_tensor(1, Int32)
                fx.copy(rd32, fx.make_view(fx.add_offset(sS_i32, off), fx.make_layout(1, 1)), t)
                return fx.Int32(Vec(fx.memref_load_vec(t))[0]).shrui(xs_shift)

            # Row r's 16-B block b sits at block b ^ (r // 2 % 8): the 16 lanes of a
            # ds_read_b128 cycle (rows r..r+15, one block) cover all 64 banks.
            a_lo = [lc * 32 + ((h * 4 + lg) ^ ((lc // 2) % 8)) * 4 for h in range(2)]  # i32 units

            def read_a(slot, mi):
                parts = []
                for h in range_constexpr(2):
                    t = fx.make_rmem_tensor(4, Int32)
                    off = a_lo[h] + (slot * SLOT + mi * 2048) // 4
                    fx.copy(rd128, fx.make_view(fx.add_offset(sA_i32, off), fx.make_layout(4, 1)), t)
                    parts.append(Vec(fx.memref_load_vec(t)))
                return parts[0].shuffle(parts[1], list(range(8)))

            def mfma(wf, af, acc, kb, wsc, xsb):
                if const_expr("nomfma" in abl):
                    wv, av = Vec(wf), Vec(af)
                    x = fx.Int32(wv[0]) ^ fx.Int32(av[0]) ^ fx.Int32(wv[7]) ^ fx.Int32(av[7])
                    f = Vec.from_elements([x, x, x, x], Int32).bitcast(fx.Float32)
                    return (Vec(acc) + f).ir_value()
                return rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                    T.vec(4, T.f32),
                    [_iv(wf), _iv(af), acc, 0, 0, kb % 4, _iv(wsc[kb // 4]), 0, _iv(xsb)],
                )

            # ---- ROPE: this wave's head dims d0 + [0, 32).  RoPE waves (d0 >= 448)
            # DMA their rows' positions into LDS in the prologue's async group
            # (landed at sync(0)), then CS_PER tiles' cos | sin per step from step
            # 0 (async group of step s + RING - 2, landed long before the last
            # step's epilogue).  No VGPRs are held across steps: at M = 384 the
            # 8-wave plan has none to spare.
            CS_PER = 2
            CS_TILES = {s_: list(range(s_ * CS_PER, min(NMI, (s_ + 1) * CS_PER))) for s_ in range(-(-NMI // CS_PER))}
            assert not ROPE or len(CS_TILES) - 1 + RING - 2 < S_TOTAL - 1
            d0 = n0 % 512
            rope = d0 >= 448
            rslot = rope.select((d0 - 448) // 32, fx.Int32(0))
            cs_lane = rope.select((d0 - 448) * 2, fx.Int32(0)) + lg * 16  # cos/sin j = (d - 448) / 2, 4 B each
            posv = {}
            P_OFF = 2 * NMI * 2 * 1024  # positions after the cos | sin
            if const_expr(ROPE):
                _i8g4p = fx.PointerType.get(T.i8, address_space=fx.AddressSpace.Global, alignment=4)
                pos_flat = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(
                        fx.Tensor(
                            fx.make_view(fx.inttoptr(_i8g4p, fx.Int64(a_pos) + fx.Int64(m0) * 8), fx.make_layout(1 << 30, 1))
                        ),
                        max_size=False,
                        num_records_bytes=fx.Int64(rows_left) * 8,
                    ),
                    fx.make_layout(1, 1),
                )
                rs_qsi = _rsrc(fx.Int64(a_qsi), 4)
                cs_flat = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(
                        fx.Tensor(fx.make_view(fx.inttoptr(_i8g, fx.Int64(a_cs)), fx.make_layout(1 << 30, 1))),
                        max_size=False,
                        num_records_bytes=fx.Int64(csr) * 256,
                    ),
                    fx.make_layout(1, 1),
                )

            def dma_pos():
                if rope:
                    for i in range_constexpr(-(-rows_total // 64)):
                        off = rocdl.readfirstlane(T.i32, _iv(P_OFF + rslot * 1024 + i * 256))
                        dst = fx.make_view(fx.add_offset(sC_i8, off), fx.make_layout(1, 1))
                        fx.copy(dma32, fx.slice(pos_flat, (None, (i * 64 + lane) * 8)), dst)

            def read_pos(mi):
                t = fx.make_rmem_tensor(1, Int32)
                off = (P_OFF + rslot * 1024) // 4 + mi * 16 + lc
                fx.copy(rd32, fx.make_view(fx.add_offset(sC_i32, off), fx.make_layout(1, 1)), t)
                return fx.Int32(Vec(fx.memref_load_vec(t))[0])

            def cs_off(mi, h):
                return ((rslot * NMI + mi) * 2 + h) * 1024

            def cs_op(mi, h):
                def op():
                    if const_expr(h == 0 and mi not in posv):  # the positions of this step's tiles
                        for mj in CS_TILES[mi // CS_PER]:
                            posv[mj] = read_pos(mj)
                    p = posv[mi] if h == 0 else posv.pop(mi)
                    if rope:
                        gbyte = p * 256 + h * 128 + cs_lane
                        off = rocdl.readfirstlane(T.i32, _iv(cs_off(mi, h)))
                        dst = fx.make_view(fx.add_offset(sC_i8, off), fx.make_layout(1, 1))
                        fx.copy(dma128, fx.slice(cs_flat, (None, gbyte)), dst)

                return op

            def read_cs(mi, h):
                t = fx.make_rmem_tensor(4, Int32)
                off = (cs_off(mi, h) + lane * 16) // 4
                fx.copy(rd128, fx.make_view(fx.add_offset(sC_i32, off), fx.make_layout(4, 1)), t)
                return Vec(fx.memref_load_vec(t)).bitcast(fx.Float32)

            def store_codes(c, mi, x, cv, sv):
                y = x
                if const_expr(cv is not None):
                    y = []
                    for i in range_constexpr(4):
                        e, o = x[2 * i], x[2 * i + 1]
                        y += [fx.math.fma(e, cv[i], -(o * sv[i])), fx.math.fma(o, cv[i], e * sv[i])]
                lim = fx.Float32(448.0)
                y = [_minnum(_maxnum(v * qsi[0], -lim), lim) for v in y]
                codes = Vec.from_elements(_codes(y), Int32)
                off = (sum(chunks[:c]) + mi * 16 + lc) * N + lg * 8
                rocdl.raw_ptr_buffer_store(_iv(codes), rs_out, _iv(fx.Int32(off)), _iv(fx.Int32(0)), aux=_aux0(_knob(abl, "saux")))

            def store_tile_rope(c, mi, a0, a1):
                # bf16 rounding of the GEMM output, then rope_fp8_kv_insert's query
                # math on it, op for op; only the RoPE waves read cos | sin.
                w = Vec(a0).shuffle(Vec(a1), list(range(8))).to(BFloat16).bitcast(Int32)
                x = []
                for i in range_constexpr(4):
                    wi = fx.Int32(w[i])
                    x += [(wi << 16).bitcast(fx.Float32), (wi & -65536).bitcast(fx.Float32)]
                cv, sv = csv.pop(mi)  # read with the last K step's A fragment
                if rope:
                    store_codes(c, mi, x, cv, sv)
                else:
                    store_codes(c, mi, x, None, None)

            def store_tile(c, mi, a0, a1):
                if const_expr(ROPE):
                    store_tile_rope(c, mi, a0, a1)
                    return
                r0 = sum(chunks[:c])
                row_off = (r0 + mi * 16 + lc) * (N * 2)
                if const_expr("noremap" in abl):
                    parts = [(Vec(a).to(BFloat16).bitcast(Int32), row_off + (t * 16 + lg * 4) * 2) for t, a in ((0, a0), (1, a1))]
                else:
                    v = Vec(a0).shuffle(Vec(a1), list(range(8)))
                    parts = [(v.to(BFloat16).bitcast(Int32), row_off + lg * 16)]
                for v, off in parts:
                    if const_expr("nost" in abl):
                        if m < fx.Int32(0):
                            rocdl.raw_ptr_buffer_store(_iv(v), rs_out, _iv(fx.Int32(off)), _iv(fx.Int32(0)), aux=_aux0(_knob(abl, "saux")))
                    else:
                        rocdl.raw_ptr_buffer_store(_iv(v), rs_out, _iv(fx.Int32(off)), _iv(fx.Int32(0)), aux=_aux0(_knob(abl, "saux")))

            # ---- A via VGPRs ("av"): global -> VGPR at step e's sync, -> LDS
            # (same layout as the DMA) at step e + 1's sync.
            AV = "av" in abl
            rs_x = _rsrc(fx.Int64(a_x) + fx.Int64(m0) * K, fx.Int64(rows_left) * K)
            pend = {}

            def av_load_ops(s):
                _, c, kb = steps[s]
                rows = chunks[c]
                r0 = sum(chunks[:c])
                RB = TPB * 16

                def round_op(i):
                    def op():
                        row = i * (TPB // 8) + tid // 8
                        col = (tid % 8) ^ ((row // 2) % 8)
                        pend.setdefault(s, {})[i] = _bload(rs_x, (r0 + row) * K + kb * 128 + col * 16, 0, 4, _knob(abl, "xaux"))

                    return op

                assert rows * 128 % RB == 0
                return [round_op(i) for i in range(rows * 128 // RB)]

            def av_write(s):
                RB = TPB * 16
                for i, data in sorted(pend.pop(s).items()):
                    t = fx.make_rmem_tensor(4, Int32)
                    t.store(data)
                    off = ((s % RING) * SLOT + i * RB) // 4 + tid * 4
                    fx.copy(rd128, t, fx.make_view(fx.add_offset(sA_i32, off), fx.make_layout(4, 1)))

            # Odd row tiles start late ("sl<n>": n x 127 x 64 clk): their weight
            # reads then hit the L2 their even partner (same XCD) filled.
            if const_expr(_knob(abl, "sl") > 0):
                if bm % 2 == 1:
                    for _ in range_constexpr(_knob(abl, "sl")):
                        rocdl.s_sleep(127)
            # ---- prologue: oldest first (vmcnt retires in order)
            ws_raw = load_ws()
            if const_expr(ROPE):
                dma_pos()
            qsi = []
            if const_expr(ROPE):
                qsi.append(fx.Int32(rocdl.raw_ptr_buffer_load(T.i32, rs_qsi, _iv(fx.Int32(0)), _iv(fx.Int32(0)), aux=0)).bitcast(fx.Float32))
            dma_scale_panel()
            rocdl.asyncmark()
            wregs = [None] * _KB
            for s in range_constexpr(RING - 2):
                if const_expr(s < S_TOTAL):
                    if const_expr(AV):
                        for op in av_load_ops(s):
                            op()
                        av_write(s)
                    else:
                        dma_a(s)
                rocdl.asyncmark()
                if const_expr(s < DB):
                    wregs[s] = load_w(s)
            for kb in range_constexpr(RING - 2, DB):
                wregs[kb] = load_w(kb)
            wsc = pack_scales(ws_raw)

            # ---- unit stream: unit = (step e, 16-row tile mi); its A fragment
            # (and its x_scale byte) is read LA units ahead of its MFMAs.
            # Step e's reads are preceded by its sync: A(e) landed in every
            # wave and every wave is past step e - 2's MFMAs (so its reads) ->
            # refill that slot with A(e + RING - 2).
            units = [(e, mi) for e in range(S_TOTAL) for mi in range(chunks[steps[e][1]] // 16)]
            frags = {}
            xsb = {}

            # VMEM issue is paced: a burst fills the wave's memory queue and
            # stalls its MFMAs, so step s's DMA and weight loads are queued at
            # its sync and issued ~evenly over its units.
            vq = []

            def drain(n):
                for op in _take(vq, n):
                    if const_expr(op is None):
                        rocdl.asyncmark()
                    else:
                        op()

            def w_op(kb, t):
                def op():
                    wregs[kb][t] = load_w_t(kb, t)

                return op

            def sync(s):
                _, c, kb = steps[s]
                drain(1 << 30)
                rocdl.wait_asyncmark(RING - 3)
                rocdl.s_barrier()
                if const_expr(AV):
                    if const_expr(s >= 1 and s + RING - 3 < S_TOTAL):
                        av_write(s + RING - 3)
                    if const_expr(s + RING - 2 < S_TOTAL):
                        vq.extend(av_load_ops(s + RING - 2))
                elif const_expr(s + RING - 2 < S_TOTAL):
                    vq.extend(dma_a_ops(s + RING - 2))
                if const_expr(ROPE and s in CS_TILES):
                    vq.extend([cs_op(mi, h) for mi in CS_TILES[s] for h in range(2)])
                vq.append(None)
                if const_expr(c == 0 and kb + DB < _KB):
                    if const_expr("nob" in abl):
                        wregs[kb + DB] = wregs[(kb + DB) % DB]
                    else:
                        wregs[kb + DB] = [None, None]
                        vq.extend([w_op(kb + DB, t) for t in range(2)])
                n_ops = sum(1 for o in vq if o is not None)
                rate[0] = -(-n_ops // (chunks[c] // 16))

            def issue(u):
                s, mi = units[u]
                if const_expr(mi == 0):
                    sync(s)
                if const_expr("noalds" in abl and u >= 2):
                    frags[u] = first_frags[u % 2]
                else:
                    frags[u] = read_a(s % RING, mi)
                    first_frags.append(frags[u])
                xsb[u] = read_xs(steps[s][1], mi, steps[s][2])
                if const_expr(ROPE and steps[s][2] == _KB - 1):
                    csv[mi] = (read_cs(mi, 0), read_cs(mi, 1))

            first_frags = []
            csv = {}
            rate = [1]
            zero = fx.full(4, 0.0, fx.Float32).ir_value()
            accs = {}
            for u in range_constexpr(min(LA, len(units))):
                issue(u)
            for u in range_constexpr(len(units)):
                nxt = u + LA < len(units)
                syncs = nxt and units[u + LA][1] == 0
                if const_expr(nxt and not syncs):
                    issue(u + LA)
                s, mi = units[u]
                _, c, kb = steps[s]
                if const_expr(kb == 0):
                    accs[(c, mi, 0)] = zero
                    accs[(c, mi, 1)] = zero
                af = frags.pop(u)
                drain(rate[0])
                xb = xsb.pop(u)
                for t in range_constexpr(2):
                    accs[(c, mi, t)] = mfma(wregs[kb][t], af, accs[(c, mi, t)], kb, wsc, xb)
                if const_expr(syncs):
                    issue(u + LA)
                if const_expr(kb == _KB - 1):
                    store_tile(c, mi, accs.pop((c, mi, 0)), accs.pop((c, mi, 1)))
            drain(1 << 30)

        kern(
            fx.Int64(fx.ptrtoint(arg_out)),
            fx.Int64(fx.ptrtoint(arg_x)),
            fx.Int64(fx.ptrtoint(arg_w)),
            fx.Int64(fx.ptrtoint(arg_xs)),
            fx.Int64(fx.ptrtoint(arg_ws)),
            i32_m,
            fx.Int64(fx.ptrtoint(arg_pos)),
            fx.Int64(fx.ptrtoint(arg_cs)),
            fx.Int64(fx.ptrtoint(arg_qsi)),
            i32_csr,
            value_attrs={"rocdl.waves_per_eu": {4: 1, 8: 2}.get(NW, 0)},
        ).launch(grid=(N // (NW * 32), NMT, 1), block=(TPB, 1, 1), stream=stream)

    return flyc.jit(launch.func)


_compiled: dict = {}
# Tuning overrides (0 / "" = _plan's choice).
PLAN = ""
RING = 0
DB = 0
LA = 2
ABL = ""


def prepare(weight: torch.Tensor, weight_scale: torch.Tensor):
    """Checkpoint weight [N, K] e4m3 + [N/32, K/32] e8m0 -> production layout
    (AITER shuffle_weight(w, (16, 16)), scale unchanged)."""
    from aiter.ops.shuffle import shuffle_weight

    assert tuple(weight.shape) == (N, K) and tuple(weight_scale.shape) == (N // 32, K // 32)
    return shuffle_weight(weight.contiguous(), (16, 16)), weight_scale.contiguous().view(torch.uint8)


def run(x: torch.Tensor, x_scale: torch.Tensor, prepared, out: torch.Tensor | None = None) -> torch.Tensor:
    import flydsl.compiler as flyc

    w, ws = prepared
    M = x.shape[0]
    assert 1 <= M <= MAX_M and x.shape[1] == K
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if M <= _FALLBACK_M and not PLAN:
        from aiter import gemm_a8w8_blockscale_bpreshuffle

        e8m0 = torch.float8_e8m0fnu
        gemm_a8w8_blockscale_bpreshuffle(x, w, x_scale.view(e8m0), ws.view(e8m0), torch.bfloat16, out=out)
        return out
    plan, nmt, nw, ring, db = _plan(M)
    if PLAN:
        plan, nmt, nw = PLAN.split("|")[0], int(PLAN.split("|")[1]), int(PLAN.split("|")[2])
    key = (plan, nmt, nw, RING or ring, DB or db, LA, ABL)
    args = (_ptr(out), _ptr(x), _ptr(w), _ptr(x_scale), _ptr(ws), M, _ptr(out), _ptr(out), _ptr(out), 0, _stream(), *key)
    cf = _compiled.get(key)
    if cf is None:
        _compiled[key] = flyc.compile(_launcher(), *args)
    else:
        cf(*args)
    return out


def run_rope(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    prepared,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_scale_inv: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """e4m3 query [M, 64, 512] = the query half of amd_kernels' rope_fp8_kv_insert
    on `run`'s bf16 output, bit for bit, for _FALLBACK_M < M <= MAX_M."""
    import flydsl.compiler as flyc

    w, ws = prepared
    M = x.shape[0]
    assert _FALLBACK_M < M <= MAX_M and x.shape[1] == K
    assert positions.dtype == torch.int64 and positions.is_contiguous() and positions.shape[0] >= M
    assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous() and cos_sin_cache.shape[1] == 64
    assert q_scale_inv.dtype == torch.float32
    if out is None:
        out = torch.empty((M, N // 512, 512), dtype=torch.float8_e4m3fn, device=x.device)
    plan, nmt, nw, ring, db = _plan(M)
    key = (plan, nmt, nw, RING or ring, DB or db, LA, ABL, 1)
    args = (_ptr(out), _ptr(x), _ptr(w), _ptr(x_scale), _ptr(ws), M, _ptr(positions), _ptr(cos_sin_cache),
            _ptr(q_scale_inv), cos_sin_cache.shape[0], _stream(), *key)
    cf = _compiled.get(key)
    if cf is None:
        _compiled[key] = flyc.compile(_launcher(), *args)
    else:
        cf(*args)
    return out


def _ptr(t: torch.Tensor):
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


def _stream():
    import flydsl.expr as fx

    return fx.Stream(torch._C._cuda_getCurrentRawStream(torch.cuda.current_device()))
