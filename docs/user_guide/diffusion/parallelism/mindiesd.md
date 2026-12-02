# MiniMax-H3 MindIE-SD parallel attention

Use a matching MindIE-SD dev build and native plugin/OPP exposing `mindiesd.build_rf_attention_plan` and `mindiesd.parallel.{ParallelState, distributed_sparse_attention}`:

- A2/A3: `rf_v2` BF16/FP16 with `cann`, or `rf_v3` BF16/FP16 with `eagle`; communication uses the selected precision.
- A5: `rf_v3` with `mix`/`eagle` or `mxfp8`/`cann`; communication defaults to BF16.

Admission requires equal `[1,S_local,H,D]` Q/K/V on NPU, strict Ulysses and divisible heads. CP requires hoisting, U4/U8, CP2/CP4, world 8/16/32 and D128; pure-Ulysses MXFP8 also requires D128.
Ring, paged/reference KV, reference isolation, joint attention, VDN and gate compression decline delegation. Hoisting requires compatible main-DiT layers, no schedule, one request and no reference isolation/reuse.

Configuration: `{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"sparsity":0.8,"precision":"bf16","sparse_type":"rf_v3","parallel":{}}}}`.

Pass this JSON through `--diffusion-attention-config`; omit `parallel` for ordinary Omni attention. `overlap_comm=false` selects serial SDK execution; `optimize_attention_pipeline` reuses preparation/buffers, and `rainfusion_reorder_hoist=true` relabels rows/timestep caches before sharding.
`quantized_comm=true` sends INT8 Q/K and FP8 V for mix, or MXFP8 Q/K/V and E8M0 scales; enable consistently on all workers. Confirm SDK rank/world/mode logs at a sparse step and follow the [benchmark contract](../../../design/feature/attention_backend_selection.md#mindie-sd-benchmarking).
