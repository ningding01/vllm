# rocm_overlay

Files of the Python packages next to vLLM in the ROCm image (`aiter`, `amd_kernels`) that the DeepSeek-V4.1-Flash
decode changes on this branch replace, in the image's site-packages layout: copy `rocm_overlay/<package>/...` over
`/usr/local/lib/python3.14/dist-packages/<package>/...` of `vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616`
(digest `sha256:656af39d430c792ffaf5d3131f27b5f86667408ade313780a33b09b5968d0961`; amd-kernels
0.0.1.dev21+g528ec21d5, aiter 0.1.29.post1).

- `aiter/ops/flydsl/kernels/mega_moe/`: single-kernel MegaMoE for the DSpark draft layers.
- `amd_kernels/attention/rope_fp8_kv_insert_h64_d512_rot64/`: KV-only RoPE insert (q RoPE moves into the wq_b GEMM).
- `amd_kernels/moe/router_sqrtsoftplus_top6_h5120_e384/`: logical-to-physical expert remap in the top-6 epilogue;
  router GEMM tiles of AITER #8367 with a `sched_barrier` per load batch, picked per row-count bucket.
- `amd_kernels/moe/router_sqrtsoftplus_top3_h5120_e128/`: the same `sched_barrier` for the DSpark draft router.
- `amd_kernels/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/`, `amd_kernels/moe/__init__.py`: the shared expert,
  kept in FP8, inside the fused EP8 MoE launch.
