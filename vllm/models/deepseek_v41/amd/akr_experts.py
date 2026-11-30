# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route `fused_ep8`: DeepSeek-V4.1-Flash's routed experts under EP8 as one
persistent amd_kernels launch per rank (MXFP8 quant, dispatch, GEMM1 with
clamped SwiGLU, GEMM2, combine), behind `DeepseekV4AiterMegaMoEExperts`.

The kernel reads the tensors MegaMoE already holds (no copy), so MegaMoE stays
the fallback of every call. Dispatch and combine are collective: the branch is
decided by `akr_config.dp_rows`, the DP-group maximum row count of the step, so
all EP ranks take the same one; above `MAX_ROWS` rows per rank MegaMoE runs.
Building the expert-parallel context and its warm-up are collectives too; both
run at load on every rank in the same order, before graph capture.
"""

import os
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.deepseek_v41.amd import akr_config, akr_hooks, akr_kernels

logger = init_logger(__name__)

# rows per rank the kernel takes (the DP-group maximum decides)
MAX_ROWS = 1024
# the layers' FP8 shared expert runs inside the fused launch (its MLP is then
# skipped wherever the launch serves): VLLM_AKR_FUSE_SHARED=1
FUSE_SHARED = os.environ.get("VLLM_AKR_FUSE_SHARED", "0") == "1"
# check the first N fused calls (all layers) against the routed-only launch +
# the stock shared expert, logging cosine and max difference (a second
# context; needs --enforce-eager): VLLM_AKR_FUSE_SHARED_CHECK=N
FUSE_SHARED_CHECK = int(os.environ.get("VLLM_AKR_FUSE_SHARED_CHECK", "0"))
_checked = [0]


def unsupported_reason(experts) -> str | None:
    """Why a MegaMoE layer cannot run the fused EP kernel (None: it can). Only
    config and shapes, so every rank reaches the same answer."""
    if experts.fuse_shared_expert:
        return "the shared expert is fused into the routed experts"
    if experts.swiglu_limit not in (0.0, 10.0):
        return f"SwiGLU limit {experts.swiglu_limit}"
    return akr_kernels.fused_ep_unsupported_reason(experts, MAX_ROWS)


class FusedEp8:
    """`DeepseekV4AiterMegaMoEExperts.akr` of one layer."""

    def __init__(self, ep, weights, sw=None, check=None) -> None:
        self.ep = ep
        self.weights = weights
        # the shared expert, fused (None: the layer runs it on its own)
        self.sw = sw
        # (routed-only context, shared MLP, layer name) for FUSE_SHARED_CHECK
        self.check = check

    def serves(self, m: int) -> bool:
        return m <= MAX_ROWS and akr_config.serves("fused_ep8", akr_config.dp_rows(m))

    def runs_shared(self, m: int) -> bool:
        """Whether this layer's launch at `m` rows includes the shared expert
        (the layer then skips its shared MLP): the one test every caller uses."""
        return self.sw is not None and self.serves(m)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        x_quant: QuantizedActivation | None,
    ) -> torch.Tensor | None:
        m = hidden_states.shape[0]
        if not self.serves(m):
            return None
        out = akr_kernels.fused_ep_moe(
            self.ep,
            self.weights,
            hidden_states,
            x_quant,
            topk_weights,
            topk_ids,
            rows=akr_config.dp_rows(m),
            sw=self.sw,
        )
        # every rank counts the same calls: the reference launch is a collective
        if self.check is not None and _checked[0] < FUSE_SHARED_CHECK:
            _checked[0] += 1
            ref_ep, mlp, name = self.check
            routed = akr_kernels.fused_ep_moe(
                ref_ep,
                self.weights,
                hidden_states,
                x_quant,
                topk_weights,
                topk_ids,
                rows=akr_config.dp_rows(m),
            )
            ref = routed + mlp(hidden_states, x_quant)
            a, b = out.float(), ref.float()
            cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0)
            rows = torch.nn.functional.cosine_similarity(a, b, 1) if m else cos
            logger.info(
                "fused shared check %s m=%d cos=%.7f min_row=%.6f max|d|=%.4g max|ref|=%.4g",
                name,
                m,
                cos.item(),
                rows.min().item() if m else 1.0,
                (a - b).abs().max().item() if m else 0.0,
                b.abs().max().item() if m else 0.0,
            )
        return out


# expert-parallel contexts of this process, by layer geometry
_contexts: dict[tuple[int, ...], Any] = {}


def post_load(model) -> None:
    """Attach the kernel to every eligible layer and build the expert-parallel
    context (collectives: same order on every rank, before graph capture)."""
    from vllm.models.deepseek_v4.amd.mega_moe import DeepseekV4AiterMegaMoEExperts

    layers = []
    for experts in model.modules():
        if not isinstance(experts, DeepseekV4AiterMegaMoEExperts):
            continue
        why = unsupported_reason(experts) if experts._runtimes else "not finalized"
        if why is None:
            layers.append(experts)
        else:
            logger.info_once(
                "amd_kernels fused_ep8 off for %s: %s", experts.prefix, why
            )
    if not layers:
        if not akr_hooks.is_draft(model):
            akr_config.fail("fused_ep8", "no eligible MegaMoE layer")
        return
    first = layers[0]
    # one context per process serves every layer: with a placement plan the
    # slots per rank must agree
    mismatched = [e for e in layers if e.num_local_experts != first.num_local_experts]
    for experts in mismatched:
        logger.warning(
            "amd_kernels fused_ep8 off for %s: %d experts per rank, not %d",
            experts.prefix,
            experts.num_local_experts,
            first.num_local_experts,
        )
    layers = [e for e in layers if e.num_local_experts == first.num_local_experts]
    # Like DeepGEMM MegaMoE, each layer decides on its own whether its launch
    # runs the shared expert; a layer that does not runs its shared MLP. The
    # context can run the shared expert when any layer does (routed-only calls
    # stay valid on it).
    sws = _shared_weights(model, layers) if FUSE_SHARED else [None] * len(layers)
    any_shared = any(sw is not None for sw in sws)
    key = (
        first.hidden_size,
        first.intermediate_size,
        first.top_k,
        first.num_local_experts,
        any_shared,
    )
    if key not in _contexts:
        _contexts[key] = akr_kernels.fused_ep_context(first, any_shared)
    ep = _contexts[key]
    ref_ep = None
    if any_shared and FUSE_SHARED_CHECK:
        if _enforce_eager():
            ref_ep = akr_kernels.fused_ep_context(first, False)
        else:
            logger.warning(
                "VLLM_AKR_FUSE_SHARED_CHECK ignored: the check needs --enforce-eager"
            )
    mlps = _shared_mlps(model, layers)
    for i, experts in enumerate(layers):
        check = None
        if ref_ep is not None and sws[i] is not None:
            check = (ref_ep, mlps[i], experts.prefix)
        experts.akr = FusedEp8(ep, akr_kernels.fused_ep_weights(experts), sws[i], check)
    shared_sw = next((sw for sw in sws if sw is not None), None)
    ep.warm_up(first.akr.weights, shared_sw, routed=not all(sw is not None for sw in sws))
    if ref_ep is not None:
        ref_ep.warm_up(first.akr.weights)
    n_shared = sum(sw is not None for sw in sws)
    logger.info(
        "amd_kernels fused_ep8 on %d layers%s",
        len(layers),
        f", shared expert fused (FP8) on {n_shared}" if FUSE_SHARED else "",
    )


def _shared_mlps(model, layers) -> list:
    """The shared expert of every layer in `layers` (from the MoE block that
    holds them; None for a layer without one)."""
    owner = {}
    for mod in model.modules():
        experts = getattr(mod, "experts", None)
        if experts is not None and getattr(mod, "shared_experts", None) is not None:
            owner[id(experts)] = mod.shared_experts
    return [owner.get(id(e)) for e in layers]


def _shared_weights(model, layers) -> list:
    """Per layer, its shared expert for the fused launch, or None (logged) where
    the kernel cannot take it."""
    sws = []
    for experts, mlp in zip(layers, _shared_mlps(model, layers)):
        why = "no shared expert" if mlp is None else akr_kernels.fused_ep_shared_blocker(experts, mlp)
        if why is None:
            sws.append(akr_kernels.fused_ep_shared_weights(experts, mlp))
        else:
            logger.info_once("amd_kernels fused_ep8: shared expert of %s not fused: %s", experts.prefix, why)
            sws.append(None)
    return sws


def _enforce_eager() -> bool:
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    return bool(cfg is not None and cfg.model_config.enforce_eager)
