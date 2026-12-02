# MiniMax-H3 MindIE-SD parallel attention

Use a matching MindIE-SD dev build and native plugin/OPP exposing `mindiesd.build_rf_attention_plan` and `mindiesd.parallel.{ParallelState, distributed_sparse_attention}`:

| Path | `sparse_type` | `precision` | `bsa_backend` | Communication | Hardware |
| --- | --- | --- | --- | --- | --- |
| RainFusionAttention | `rf_v2` | `bf16` / `fp16` | `cann` | BF16 / FP16 Q/K/V | A2 / A3 |
| Eagle BSA | `rf_v3` | `bf16` / `fp16` | `eagle` | BF16 / FP16 Q/K/V | A2 / A3 |
| Eagle QBSA | `rf_v3` | `mix` | `eagle` | BF16; optionally INT8 Q/K, FP8 V | A5 |
| Native MXFP8 BSA | `rf_v3` | `mxfp8` | `cann` | BF16; optionally MXFP8 Q/K/V and E8M0 scales | A5 |

Admission requires equal `[1,S_local,H,D]` Q/K/V on NPU, strict Ulysses and divisible heads. CP requires hoisting, U4/U8, CP2/CP4, world 8/16/32 and D128; pure-Ulysses MXFP8 also requires D128.
Ring, paged/reference KV, reference isolation, joint attention, VDN and gate compression decline delegation. Hoisting requires compatible main-DiT layers, no schedule, one request and no reference isolation/reuse.

Configuration: `{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"sparsity":0.8,"precision":"bf16","sparse_type":"rf_v3","parallel":{}}}}`.

Pass this JSON through `--diffusion-attention-config`; omit `parallel` for ordinary Omni attention. `overlap_comm=false` selects serial SDK execution; `optimize_attention_pipeline` reuses preparation/buffers, and `rainfusion_reorder_hoist=true` relabels rows/timestep caches before sharding.
For mix/MXFP8, `quantized_comm=false` defaults to BF16; enable quantized transfers consistently on all workers. Confirm SDK rank/world/mode logs at a sparse step and follow the [benchmark contract](../../../design/feature/attention_backend_selection.md#mindie-sd-benchmarking).
