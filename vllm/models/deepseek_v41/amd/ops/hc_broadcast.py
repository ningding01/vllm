# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The hc-copies broadcast of the DeepSeek-V4.1 embedding, [T, H] -> [T, hc, H].

The first decoder layer of the target and of the DSpark draft starts from the
token embedding repeated over the hc_mult residual streams. torch's
`expand(...).contiguous()` / `repeat` runs that through its strided copy
kernel: 16.2 us at 384 rows x 5120 on MI355X, against about 4 us for the
15.7 MB it writes. _hc_broadcast_kernel reads each row block once and stores
it hc times (4.45 us at 384 rows), the same bytes. VLLM_DSV41_HC_BCAST=0 keeps
torch's copy.
"""

import os

import torch

from vllm.triton_utils import tl, triton

_ON = os.environ.get("VLLM_DSV41_HC_BCAST", "1") != "0"
_BLOCK = 1024


@triton.jit
def _hc_broadcast_kernel(
    x_ptr, out_ptr, x_stride, H: tl.constexpr, HC: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < H
    v = tl.load(x_ptr + row.to(tl.int64) * x_stride + cols, mask=mask)
    base = out_ptr + row.to(tl.int64) * (HC * H)
    for k in tl.static_range(HC):
        tl.store(base + k * H + cols, v, mask=mask)


def hc_broadcast(x: torch.Tensor, hc: int) -> torch.Tensor:
    """`x` [T, H] repeated to a contiguous [T, hc, H]."""
    if not _ON or not x.is_cuda or x.dim() != 2 or x.stride(1) != 1:
        return x.unsqueeze(1).expand(-1, hc, -1).contiguous()
    t, h = x.shape
    out = torch.empty((t, hc, h), dtype=x.dtype, device=x.device)
    if t:
        grid = (t, triton.cdiv(h, _BLOCK))
        _hc_broadcast_kernel[grid](x, out, x.stride(0), h, hc, _BLOCK)
    return out
