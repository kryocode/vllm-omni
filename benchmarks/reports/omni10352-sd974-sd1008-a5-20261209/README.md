# A5 Ref2VA retest: Omni PR10352 + SD PR974/1008

This report records the completed four-step Ref2VA retest using **only Omni PR10352** together with **MindIE-SD PR974 and PR1008**. The source revisions below identify the tested implementation; the branch carrying this report is a publication destination, not a claim that its current code produced these results.

## Workload and source revisions

- Hardware: Ascend950PR (A5), 8-NPU Ulysses and 16-NPU CP2 x U8.
- Input: text, reference video and reference audio; seed 42; eight-second output.
- DiT: four steps, 50 layers, 56 heads, 103359 tokens.
- LO off; encoder caches off (`enable_prefix_caching=false`, `mm_processor_cache_gb=0`).
- `torch.use_deterministic_algorithms(True)` enabled uniformly. CPU binding was not enabled.
- Mix: RF-v3 INT8+FP8 Eagle QBSA (`rf_v3 / mix / eagle`); quantized communication uses Q/K INT8 and V FP8.
- MXFP8: RF-v3 MXFP8 BSA (`rf_v3 / mxfp8 / cann`); quantized communication carries Q/K/V MXFP8 and E8M0 scales.
- A+B: communication overlap and attention pipeline optimization.

| Source | Tested revision |
| --- | --- |
| omni_pr10352 | `457c21c6a69e1e84882b8c9c1ea13e48245bfe14` |
| omni_base | `d4eeadee5000e4b7c0403b961488d5964d2e5c1a` |
| sd_pr974 | `87c32b39c3ca3042e81c19972da73809e98cdeca` |
| sd_pr1008 | `8ebf2313a8ba54a1b51df8efc770c8885e107c61` |
| sd_base | `47efd24314f559282aeb6e045708e5013cd06c67` |
| sd_integrated_head | `2570b6c82f6fc1bdaf8e0b6f7fa8e15c22649004` |

Omni PR11026 and PR11027 were not applied. Native Omni MXFP8 is unsupported by the tested source API; no timing is fabricated.

## Refreshed performance and communication bandwidth

| Configuration | Mix DiT(s) | Mix A2A(GB/s) | MXFP8 DiT(s) | MXFP8 A2A(GB/s) |
| --- | ---: | ---: | ---: | ---: |
| 1. Native Omni, U8 | 13.0342 | 143.3561 | Unsupported | — |
| 2. SD, U8, quantized communication | 13.7477 | 137.1609 | 15.1331 | 136.2161 |
| 3. SD, U8, quantized communication, A+B | 12.2261 | 33.4533 | 13.6887 | 28.0967 |
| 4. SD, CP2 x U8, quantized communication, A+B | 7.5896 | 50.6952 | 8.6435 | 41.1868 |
| 5. SD, U8, BF16 communication | 12.9611 | 141.6488 | 14.4249 | 131.0458 |
| 6. SD, U8, BF16 communication, A+B | 12.0633 | 41.2144 | 13.7252 | 49.3665 |
| 7. SD, CP2 x U8, BF16 communication, A+B | 7.2334 | 67.1365 | 8.5231 | 57.7364 |

## Scaling to 16 NPUs

| Communication, A+B enabled | Mix speedup / linearity | MXFP8 speedup / linearity |
| --- | ---: | ---: |
| Quantized | 1.6109x / 80.55% | 1.5837x / 79.18% |
| BF16 | 1.6677x / 83.39% | 1.6104x / 80.52% |

## Measurement and validation

Each stage completed two full successful warmups and three formal requests. Primary DiT testing covered 23 stages, 46 warmups and 69 formal requests. Independent bandwidth diagnostics covered 13 configurations, 26 warmups and 39 formal requests. All parent jobs succeeded and their engines and guardians drained.

Rows 3 and 6 use the mean of the before/after U8 control medians in the corresponding U8 -> CP2 x U8 -> U8 window. Rows 4 and 7 use that same-window control for speedup; linearity is speedup / 2. Other DiT rows use the median of three formal maximum-rank synchronized DiT samples. Diagnostic DiT timings are excluded from the primary results.

A2A bandwidth is calculated separately for each rank: sum off-rank send bytes across three formal requests, divide by summed measured device-event intervals, then take the median across ranks. GB uses 10^9 bytes. Equal-split eight-rank A2A excludes self traffic (`send_bytes *7/8`) and does not add receive bytes. The 16-NPU configuration has two eight-rank A2A groups; CP collectives are excluded.

This is **effective sending bandwidth over device-event intervals**, including exposed queue/launch/stream completion effects. It is not a hardware link counter or peak link bandwidth. Per layer, serial paths issue 4 A2As and pipeline paths issue 28. Pure-U8 MXFP8 quantized A+B includes an additional asynchronous V-scale A2A, for 29 total. The full 200 step/layer cells therefore account for 800/5600/5800 calls per formal request, checked independently on every rank.

Final checks passed 20 CPU tests and 9918 frozen-file fingerprints. All 13 same-configuration diagnostic outputs matched the primary test MP4 SHA256/MD5 and media properties; deployment file contents also matched byte for byte. Cross-configuration numerical and visual quality is **not accepted**, so this report does not claim lossless equivalence between quantization or parallel configurations.

Original default-mode failures and failed V2 bandwidth data remain archived and are excluded from these final numbers. No new performance optimization is claimed from comparing absolute bandwidth values across configurations.

## Data and provenance

- [Full-precision results and formal DiT samples](results.json).
- [Per-rank bandwidth numerators, measured denominators, validation summary and archive locations](verification.json).

The current version excludes test videos, audio files, prompt text, tensors, profiling files, logs, weights and credentials. Test inputs must be supplied separately. The verification file identifies retained local archives; these paths require access to the experiment server and are not independently downloadable GitHub assets.

This result document was prepared with AI assistance and checked against the accepted experiment records.

The test server inventory, pinned software and image, validation procedure
and archived HTTP end-to-end times are available in the
[test environment and validation record](environment-and-validation.md).

The [complete test procedure](test-procedure.md) expands the test into four
scenarios: Mix U8, Mix CP2 × U8, MXFP8 U8, and MXFP8 CP2 × U8. It includes
container and environment commands, official-style CLI launches with inline
attention configuration, and direct curl requests. These launches use the
complete diffusion pipeline and require no external deployment JSON file.
The archived results above used the two-stage disaggregated pipeline; they
are not measurements of the simplified launches. Both 16-NPU scenarios
target linearity above 80%; the archived quantized-communication results
are 80.55% for Mix and 79.18% for MXFP8.
