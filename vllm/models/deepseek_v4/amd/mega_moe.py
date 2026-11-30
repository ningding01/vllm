# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER MegaMoE experts (fused dispatch, MXFP4 GEMMs, combine) for DeepSeek V4."""

from typing import Any

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.online.base import (
    ONLINE_SHARED_EXPERT_QUANTIZERS,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_and_maybe_dequant_weights,
    kMxfp4Static,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2, prev_power_of_2

logger = init_logger(__name__)

# Per-rank capacities of AITER's single-kernel MegaMoE runtimes (MegaMoEV2's
# small-input defaults); a call takes the smallest one that fits.
_SINGLE_KERNEL_CAPACITIES = (256, 512)


@triton.jit
def _append_shared_expert_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    out_ids_ptr,
    out_weights_ptr,
    num_tokens,
    shared_expert_id,
    TOPK: tl.constexpr,
    ROUTED_PER_RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rows < num_tokens
    for k in tl.static_range(TOPK):
        e = tl.load(topk_ids_ptr + rows * TOPK + k, mask=mask, other=0)
        w = tl.load(topk_weights_ptr + rows * TOPK + k, mask=mask, other=0.0)
        e = tl.where(e >= 0, e + e // ROUTED_PER_RANK, e)
        tl.store(out_ids_ptr + rows * (TOPK + 1) + k, e, mask=mask)
        tl.store(out_weights_ptr + rows * (TOPK + 1) + k, w, mask=mask)
    tl.store(
        out_ids_ptr + rows * (TOPK + 1) + TOPK,
        tl.zeros_like(rows) + shared_expert_id,
        mask=mask,
    )
    tl.store(
        out_weights_ptr + rows * (TOPK + 1) + TOPK,
        tl.full([BLOCK_M], 1.0, tl.float32),
        mask=mask,
    )


def _akr_fused_ep8_takes(experts: "DeepseekV4AiterMegaMoEExperts") -> bool:
    """Whether amd_kernels' fused EP8 route takes `experts` at load
    (akr_experts.post_load), which leaves it no use for the single kernel."""
    try:
        from vllm.models.deepseek_v41.amd import akr_config, akr_experts
    except ImportError:
        return False
    return akr_config.on("fused_ep8") and akr_experts.unsupported_reason(experts) is None


def _expert_perm_set(vllm_config: VllmConfig) -> bool:
    kernel_config = getattr(vllm_config, "kernel_config", None)
    akr = getattr(kernel_config, "amd_kernels", None)
    return bool(getattr(akr, "expert_perm", ""))


class DeepseekV4AiterMegaMoEExperts(nn.Module):
    # MegaMoEV2 owns large symmetric-heap buffers, so every layer shares one
    # instance and passes its own weights per call.
    _runtime_cache: dict[tuple, Any] = {}
    # DeepSeek-V4.1 amd_kernels fused EP8 route (akr_experts), set at load
    akr: Any = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        swiglu_limit: float | None,
        fuse_shared_expert: bool = False,
        prefix: str = "",
    ):
        super().__init__()
        ep_group = get_ep_group()
        self.ep_rank = ep_group.rank_in_group
        self.ep_size = ep_group.world_size
        # DeepSeek-V4.1 static expert placement (akr_eplb): None is the identity
        # placement; with a plan each rank holds S >= num_experts / ep slots.
        self._perm: Any = None
        if _expert_perm_set(vllm_config):
            from vllm.models.deepseek_v41.amd import akr_eplb

            self._perm = akr_eplb.layer_perm(
                vllm_config, prefix, num_experts, self.ep_rank, self.ep_size
            )
            if self._perm is not None:
                akr_eplb.register_aiter_profile(
                    self._perm.slots_per_rank, hidden_size, intermediate_size
                )
        # the router's (logical) expert count
        self.num_logical_experts = num_experts
        # DeepSeek-V4.1 expert-load counting (akr_expert_counts), opt-in
        self._count_experts = bool(envs.VLLM_AKR_EXPERT_COUNTS)
        self.num_routed_local_experts = (
            num_experts // self.ep_size
            if self._perm is None
            else self._perm.slots_per_rank
        )
        self.experts_start_idx = self.ep_rank * self.num_routed_local_experts
        # A fused shared expert is one extra local expert per rank and one
        # extra route per token, to the token's own rank.
        self.fuse_shared_expert = fuse_shared_expert
        self.num_local_experts = self.num_routed_local_experts + fuse_shared_expert
        self.num_experts = self.num_local_experts * self.ep_size
        self.routed_top_k = top_k
        self.top_k = top_k + fuse_shared_expert
        self.shared_expert_id = (
            self.ep_rank * self.num_local_experts + self.num_routed_local_experts
        )
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.swiglu_limit = swiglu_limit or 0.0
        self.max_num_tokens = next_power_of_2(
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.prefix = prefix

        def make_param(rows: int, cols: int) -> nn.Parameter:
            param = nn.Parameter(
                torch.zeros(self.num_local_experts, rows, cols, dtype=torch.uint8),
                requires_grad=False,
            )
            set_weight_attrs(param, {"weight_loader": self.weight_loader})
            return param

        self.w13_weight = make_param(2 * intermediate_size, hidden_size // 2)
        self.w13_weight_scale = make_param(2 * intermediate_size, hidden_size // 32)
        self.w2_weight = make_param(hidden_size, intermediate_size // 2)
        self.w2_weight_scale = make_param(hidden_size, intermediate_size // 32)
        # (max_tok_per_rank, runtime), ascending by capacity.
        self._runtimes: list[tuple[int, Any]] = []
        # AITER single-kernel MegaMoE runtimes, same layout; empty when unused.
        self._single_kernel_runtimes: list[tuple[int, Any]] = []

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        if self._perm is not None:
            # every local slot holding this logical expert gets a copy
            slots = self._perm.local_slots(
                expert_id, self.experts_start_idx, self.num_routed_local_experts
            )
        else:
            local_expert_id = expert_id - self.experts_start_idx
            slots = (
                [local_expert_id]
                if 0 <= local_expert_id < self.num_routed_local_experts
                else []
            )
        if not slots:
            return False if return_success else None
        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"Unsupported expert shard id: {shard_id}")
        for slot in slots:
            expert_data = param.data[slot]
            if shard_id in ("w1", "w3"):
                shard_offset = 0 if shard_id == "w1" else self.intermediate_size
                expert_data = expert_data.narrow(
                    0, shard_offset, self.intermediate_size
                )
            expert_data.copy_(loaded_weight.view(torch.uint8))
        return True if return_success else None

    def load_shared_expert(self, shared_experts: nn.Module) -> None:
        quantize = ONLINE_SHARED_EXPERT_QUANTIZERS[kMxfp4Static]
        slot = self.num_routed_local_experts
        for linear, weight, weight_scale in (
            (shared_experts.gate_up_proj, self.w13_weight, self.w13_weight_scale),
            (shared_experts.down_proj, self.w2_weight, self.w2_weight_scale),
        ):
            packed, scale = quantize(
                get_and_maybe_dequant_weights(linear, torch.bfloat16)
            )
            weight.data[slot].copy_(packed.view(torch.uint8))
            weight_scale.data[slot].copy_(scale.view(torch.uint8))

    def finalize_weights(self) -> None:
        if self._runtimes:
            return
        if self._perm is not None:
            # the id tables live on the device before graph capture
            self._perm.tables(self.w13_weight.device)
        n = self.num_local_experts
        self.w13_weight.data = rocm_aiter_ops.shuffle_weight_a16w4(
            self.w13_weight.data, 16, True
        )
        self.w13_weight_scale.data = rocm_aiter_ops.shuffle_scale_a16w4(
            self.w13_weight_scale.data.view(-1, self.hidden_size // 32), n, True
        )
        self.w2_weight.data = rocm_aiter_ops.shuffle_weight_a16w4(
            self.w2_weight.data, 16, False
        )
        self.w2_weight_scale.data = rocm_aiter_ops.shuffle_scale_a16w4(
            self.w2_weight_scale.data.view(-1, self.intermediate_size // 32), n, False
        )
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
            FIXED_SLOT_MAX_MTPR,
        )

        # MegaMoEV2 takes fixed-slot dispatch up to FIXED_SLOT_MAX_MTPR (255 by
        # default, raised via AITER_MEGA_FIXED_SLOT_MAX_MTPR); max_tok_per_rank
        # must also be a power of two.
        fixed_slot_max_tokens = prev_power_of_2(FIXED_SLOT_MAX_MTPR)
        capacities = [self.max_num_tokens]
        if self.max_num_tokens > fixed_slot_max_tokens and self._uses_fixed_slot(
            fixed_slot_max_tokens
        ):
            capacities.insert(0, fixed_slot_max_tokens)
        self._runtimes = [(c, self.get_runtime(c)) for c in capacities]
        self._single_kernel_runtimes = self._get_single_kernel_runtimes()
        for _, runtime in self._single_kernel_runtimes:
            # The single kernel keeps W2's pointers in a per-weights dispatch
            # table that can only be built outside CUDA graph capture.
            runtime.w2_dispatch_table(self.w2_weight, self.w2_weight_scale)

    def _uses_fixed_slot(self, max_tok_per_rank: int) -> bool:
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
            build_mega_moe_bundle_plan,
        )

        return build_mega_moe_bundle_plan(
            max_tok_per_rank,
            experts_per_rank=self.num_local_experts,
            model_dim=self.hidden_size,
            inter_dim=self.intermediate_size,
            world_size=self.ep_size,
        ).fixed_slot_dispatch

    def _runtime_key(self, max_tok_per_rank: int) -> tuple:
        return (
            id(get_ep_group().cpu_group),
            torch.accelerator.current_device_index(),
            self.num_experts,
            self.top_k,
            self.hidden_size,
            self.intermediate_size,
            max_tok_per_rank,
            self.swiglu_limit,
        )

    def get_runtime(self, max_tok_per_rank: int) -> Any:
        key = self._runtime_key(max_tok_per_rank)
        runtime = self._runtime_cache.get(key)
        if runtime is None:
            from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

            runtime = MegaMoEV2(
                rank=self.ep_rank,
                world_size=self.ep_size,
                model_dim=self.hidden_size,
                inter_dim=self.intermediate_size,
                experts=self.num_experts,
                topk=self.top_k,
                quant="a8w4",
                w1=self.w13_weight,
                w1_scale=self.w13_weight_scale,
                w2=self.w2_weight,
                w2_scale=self.w2_weight_scale,
                max_tok_per_rank=max_tok_per_rank,
                swiglu_limit=self.swiglu_limit,
            )
            self._runtime_cache[key] = runtime
        return runtime

    def _get_single_kernel_runtimes(self) -> list[tuple[int, Any]]:
        """AITER's single-kernel MegaMoE runtimes, ascending by capacity, or []
        when disabled, when amd_kernels' fused EP8 takes the layer, when this
        AITER has no single kernel, or when it does not support this layout."""
        if not envs.VLLM_ROCM_AITER_MEGA_MOE_SINGLE_KERNEL or _akr_fused_ep8_takes(
            self
        ):
            return []
        try:
            from aiter.jit.utils.chip_info import get_gfx_runtime
            from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import (
                SmallMRuntime,
            )
            from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import small_m_eligible
        except ImportError:
            logger.info_once(
                "AITER MegaMoE: this AITER has no single-kernel MegaMoE; "
                "using the multi-kernel path"
            )
            return []

        device = torch.accelerator.current_device_index()
        if not small_m_eligible(
            enabled=True,
            arch=get_gfx_runtime(),
            num_cu=torch.cuda.get_device_properties(device).multi_processor_count,
            world_size=self.ep_size,
            model_dim=self.hidden_size,
            inter_dim=self.intermediate_size,
            experts=self.num_experts,
            topk=self.top_k,
            quant="a8w4",
            swiglu_limit=self.swiglu_limit,
        ):
            return []

        # The fused shared expert is the last local slot of every rank; the
        # single kernel keeps it out of its hot-expert decisions.
        shared = {"shared_experts": 1} if self.fuse_shared_expert else {}
        runtimes = []
        for capacity in _SINGLE_KERNEL_CAPACITIES:
            key = ("single_kernel", *self._runtime_key(capacity))
            runtime = self._runtime_cache.get(key)
            if runtime is None:
                runtime = SmallMRuntime(
                    rank=self.ep_rank,
                    world_size=self.ep_size,
                    model_dim=self.hidden_size,
                    inter_dim=self.intermediate_size,
                    experts=self.num_experts,
                    topk=self.top_k,
                    quant="a8w4",
                    w1=self.w13_weight,
                    w1_scale=self.w13_weight_scale,
                    w2=self.w2_weight,
                    w2_scale=self.w2_weight_scale,
                    max_tok_per_rank=capacity,
                    swiglu_limit=self.swiglu_limit,
                    **shared,
                )
                self._runtime_cache[key] = runtime
            runtimes.append((capacity, runtime))
        logger.info(
            "AITER MegaMoE %s: batches of up to %d tokens per rank use the "
            "single-kernel path",
            self.prefix,
            _SINGLE_KERNEL_CAPACITIES[-1],
        )
        return runtimes

    @staticmethod
    def _max_tokens_across_dp(num_tokens: int) -> int:
        # Dispatch is collective, so every EP rank must pick the same runtime.
        if is_forward_context_available():
            dp_metadata = get_forward_context().dp_metadata
            if dp_metadata is not None:
                num_tokens = max(
                    num_tokens, int(dp_metadata.num_tokens_across_dp_cpu.max())
                )
        return num_tokens

    def _single_kernel_runtime(self, num_tokens: int) -> Any | None:
        """The single-kernel runtime for a call of `num_tokens` (DP max taken
        here), or None when the call takes the 4-kernel path."""
        if not self._single_kernel_runtimes:
            return None
        num_tokens = self._max_tokens_across_dp(num_tokens)
        for max_tok_per_rank, runtime in self._single_kernel_runtimes:
            if num_tokens <= max_tok_per_rank:
                return runtime
        return None

    def uses_single_kernel(self, num_tokens: int) -> bool:
        """Whether a call of `num_tokens` runs on the single kernel. Its grid
        must be wholly resident on the GPU, so nothing may overlap it on
        another stream (a shared expert on the aux stream hangs it)."""
        return self._single_kernel_runtime(num_tokens) is not None

    def select_runtime(self, num_tokens: int) -> Any:
        num_tokens = self._max_tokens_across_dp(num_tokens)
        for max_tok_per_rank, runtime in self._runtimes:
            if num_tokens <= max_tok_per_rank:
                return runtime
        raise ValueError(
            f"{num_tokens} tokens exceeds MegaMoE capacity {self.max_num_tokens}"
        )

    def append_shared_expert(
        self, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Remap routed ids to the per-rank (routed + shared) layout and append
        a weight-1.0 route to this rank's shared slot."""
        num_tokens = topk_ids.shape[0]
        out_ids = torch.empty(
            (num_tokens, self.top_k), dtype=topk_ids.dtype, device=topk_ids.device
        )
        out_weights = torch.empty(
            (num_tokens, self.top_k), dtype=torch.float32, device=topk_ids.device
        )
        if num_tokens:
            block_m = 64
            _append_shared_expert_kernel[(triton.cdiv(num_tokens, block_m),)](
                topk_ids.contiguous(),
                topk_weights.to(torch.float32).contiguous(),
                out_ids,
                out_weights,
                num_tokens,
                self.shared_expert_id,
                TOPK=self.routed_top_k,
                ROUTED_PER_RANK=self.num_routed_local_experts,
                BLOCK_M=block_m,
            )
        return out_weights, out_ids

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        x_quant: QuantizedActivation | None = None,
        topk_ids_physical: bool = False,
    ) -> torch.Tensor:
        """`topk_ids_physical`: the router already mapped the ids to this layer's
        placement slots (akr_moe.Router folds the remap into its top-k)."""
        assert self._runtimes
        if self._count_experts:
            from vllm.models.deepseek_v41.amd import akr_expert_counts

            akr_expert_counts.count(self.prefix, self.num_logical_experts, topk_ids)
        if self._perm is not None and not topk_ids_physical:
            # the routers' logical ids -> physical slots (owner = id // S)
            topk_ids = self._perm.remap(topk_ids)
        if self.akr is not None:
            out = self.akr.forward(hidden_states, topk_weights, topk_ids, x_quant)
            if out is not None:
                return out
        if self.fuse_shared_expert:
            topk_weights, topk_ids = self.append_shared_expert(topk_weights, topk_ids)
        runtime = self._single_kernel_runtime(hidden_states.shape[0])
        if runtime is not None:
            runtime.bind_weights(
                self.w13_weight,
                self.w13_weight_scale,
                self.w2_weight,
                self.w2_weight_scale,
            )
            return runtime.forward(hidden_states.contiguous(), topk_weights, topk_ids)
        runtime = self.select_runtime(hidden_states.shape[0])
        # MegaMoEV2 reads these per launch; rebind to this layer's experts.
        runtime._s1_w1 = self.w13_weight
        runtime._s1_w1_scale = self.w13_weight_scale
        runtime.w2 = self.w2_weight
        runtime.w2_scale = self.w2_weight_scale
        return runtime.forward(hidden_states.contiguous(), topk_weights, topk_ids)


DeepseekV4AiterMegaMoEExperts.weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]


def finalize_mega_moe_weights(model: nn.Module) -> None:
    for module in list(model.modules()):
        experts = getattr(module, "experts", None)
        if isinstance(experts, DeepseekV4AiterMegaMoEExperts):
            if experts.fuse_shared_expert:
                experts.load_shared_expert(module.shared_experts)
                module.shared_experts = None
            experts.finalize_weights()
