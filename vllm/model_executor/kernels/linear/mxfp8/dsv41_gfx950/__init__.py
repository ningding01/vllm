# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL GEMMs for DeepSeek-V4.1's attention projections on gfx950 decode (TP1).

wq_a|wkv (1792 x 5120), wq_b (32768 x 1280), wo_a (8 x 1024 x 4096, grouped) and
wo_b (5120 x 8192). Each runs on the tensors `RocmDotScaledMxfp8LinearKernel`
already keeps for AITER's FlyDSL GEMMs -- the (16, 16)-preshuffled e4m3 weight
and its [N / 32, K / 32] E8M0 block scales -- so binding one costs no memory.
Token counts above a kernel's `MAX_M` (prefill) keep AITER's path.
`VLLM_ROCM_DSV41_GEMM=0` turns them off; a comma list (e.g. `wq_a,wo_a`) keeps
only those.
"""

import importlib
import os
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# (N, K, bmm batch) of the layer's weight -> module of this package.
_SHAPES = {
    (1792, 5120, None): "wq_a",
    (32768, 1280, None): "wq_b",
    (8192, 4096, 8): "wo_a",
    (5120, 8192, None): "wo_b",
}


class Dsv41Gemm:
    """One layer's FlyDSL GEMM: `run` (bf16 out) for 1 <= M <= `max_m`."""

    def __init__(self, module: Any, prepared: Any) -> None:
        self.module = module
        self.prepared = prepared
        self.max_m: int = module.MAX_M

    def handles(self, m: int) -> bool:
        return 1 <= m <= self.max_m

    def run(self, x: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        return self.module.run(x, x_scale, self.prepared)

    def handles_rope(self, m: int) -> bool:
        """wq_b only: whether `run_rope` takes `m` rows."""
        return hasattr(self.module, "run_rope") and self.module._FALLBACK_M < m <= self.max_m

    def run_rope(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        q_scale_inv: torch.Tensor,
    ) -> torch.Tensor:
        """wq_b only: the e4m3 query [M, 64, 512] of amd_kernels'
        `rope_fp8_kv_insert` on `run`'s output, bit for bit."""
        return self.module.run_rope(x, x_scale, self.prepared, positions, cos_sin_cache, q_scale_inv)

    def run_mxfp8_out(
        self, x: torch.Tensor, x_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """wo_a only: the output quantized like `mxfp8_e4m3_quantize`."""
        return self.module.run_mxfp8_out(x, x_scale, self.prepared)


def _wrap(name: str, module: Any, weight: torch.Tensor, scale: torch.Tensor) -> Any:
    """The module's prepared object over production's tensors (no copy)."""
    scale = scale.view(torch.uint8)
    if name == "wq_a":
        prepared = module.prepared_from_preshuffled(weight, scale)
        # The kernel picks one of a few M buckets per call; build them all now
        # so none compiles inside a CUDA-graph capture.
        module.compile_all(weight.device)
        return prepared
    if name == "wq_b":
        return weight, scale
    return module.Prepared(weight, scale)


def bind(layer: torch.nn.Module) -> Dsv41Gemm | None:
    """A FlyDSL GEMM for `layer` if its weight has one of the shapes above and
    it holds AITER's preshuffled weight with 32x32 block scales."""
    selected = os.environ.get("VLLM_ROCM_DSV41_GEMM", "wq_b,wo_b")
    if selected == "0":
        return None
    weight = getattr(layer, "weight_preshuffled", None)
    # The preshuffled tensor must be the layer's weight itself (not a second
    # copy kept beside a row-major one).
    if weight is None or weight.data_ptr() != layer.weight.data_ptr():
        return None
    n, k = weight.shape
    name = _SHAPES.get((n, k, getattr(layer, "bmm_batch_size", None)))
    scale = layer.weight_scale
    if name is None or tuple(scale.shape) != (n // 32, k // 32):
        return None
    if selected != "1" and name not in selected.split(","):
        return None
    module = importlib.import_module(f"{__name__}.{name}")
    logger.info_once(
        "DeepSeek-V4.1 %s [%d, %d]: FlyDSL GEMM for M <= %d", name, n, k, module.MAX_M
    )
    return Dsv41Gemm(module, _wrap(name, module, weight, scale))
