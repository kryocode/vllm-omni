# A5 Ref2VA test environment and validation

This record accompanies the Omni PR #10352 and MindIE-SD PR #974/#1008
retest completed on 2026-12-09 (UTC+08:00). The hardware and host software
below were read from the test server on the same date. Container software
was verified against the exact image used for inference.

## Hardware environment

| Component | Observed configuration | Count |
| --- | --- | ---: |
| AI server | Single x86-64 node. DMI product name `ByteDance System` | 1 |
| CPU | AMD EPYC 9A75, 64 cores and 128 logical CPUs per socket | 2 sockets |
| System memory | 1006.72 GiB visible to Linux (`/proc/meminfo`) | 1 node total |
| NPU | Ascend950PR, 128 GiB HBM per device | 16 devices |
| NVMe storage | ByteNVMe BD1124T081T03T8N4, 3.84 TB per device | 4 devices |
| System disk | Virtio block device, 120 GiB | 1 device |

The U8 stages used eight NPUs. The CP2 × U8 stages used all 16. All NPU
assignments came from the shared scheduler. The scheduler reported
131,072 MiB HBM on each device and `npu-smi` reported the chip model.

## Software environment

| Component | Version or revision | Evidence |
| --- | --- | --- |
| Host OS | Debian GNU/Linux 12 (bookworm), kernel `5.15.152.bsk.10-amd64` | Host OS and kernel metadata |
| Docker Engine | `20.10.24+dfsg1` | Docker server version |
| Ascend driver | `25.9.rc1.6` | Host driver package and `npu-smi` |
| Container OS | Ubuntu 22.04.5 LTS, linux/amd64 | Image metadata and OS release file |
| Python | `3.12.13` | Python header in the image and the recorded container PATH |
| CANN toolkit | `9.3.0` | x86-64 toolkit install metadata in the image |
| PyTorch | `2.10.0+cpu` | Image metadata and archived calibration |
| torch_npu | `2.10.0.post7` | Image metadata and archived calibration |
| Transformers | `5.19.0` | Image package version file |
| vLLM and Omni | vLLM `0.34.0`. Omni PR #10352 at `457c21c6a69e1e84882b8c9c1ea13e48245bfe14` | Service startup log and frozen Omni source |
| MindIE-SD | Official `dev` baseline `47efd243`, then PR #974 at `87c32b39` and PR #1008 at `8ebf2313`; native operators rebuilt | Python and operator paths select the rebuilt runtime SDK. The image's `mindiesd 3.3.0` remains installed. [Pinned source preparation](test-procedure.md#准备固定源码与模型) |
| FFmpeg and ffprobe | `2.4.3` | Mounted binaries matched their archived SHA256 fingerprints |

## 4.1 Model weights, image and test inputs

| Item | Source or identity |
| --- | --- |
| Model weights | The run mounted the local `MiniMax-H3@Ref2VA` checkpoint read-only. The accepted inventory checked 138 model files using file statistics and recorded hashes for small files. [MiniMax-H3 model card](https://huggingface.co/MiniMaxAI/MiniMax-H3) |
| Omni image tag | `quay.nju.edu.cn/ascend/vllm-omni:v0.34.0-a5` |
| Registry digest | `sha256:bbdea2430012beed06a28902da5875bf2c5380338768910b829a781e460d94a5` |
| Local image ID used by the runner | `sha256:86ada87d43772aa4f23a1b700d048c19e6015e733f43572730329512fd75f5e8` |
| Test case | One fixed Ref2VA text prompt, one reference MP4 with embedded audio, and one separate MP3 voice reference. |
| Reference MP4 SHA256 | `5c9d33dfc517438c59e93da7b3d0b2a62e3cf69bc2adb7d1b2d33d7d8df7161f` |
| Reference MP3 SHA256 | `2a48d447b343b38a2c504d5281a0c97c688db0ba87931ed9282c598bd6752454` |
| Test scripts | The experiment archive retains `package/plan_u8.json`, `package/plan_scaling.json`, the per-arm files under `package/deploy/`, and the request and media validators. The A2A run uses `comm_bandwidth_diagnostic/package_v3/`. [Evidence index](verification.json) |

The model card identifies the model family. The local inventory identifies
the checkpoint files used by this run.

## 4.2 Inference performance test

### Purpose

Verify that the pinned Omni and SD combination generates a video for
the fixed Ref2VA input and measure four-step DiT and A2A across the Mix and
MXFP8 configurations on 8 and 16 NPUs.

### Conditions

The request uses seed 42, 1344 × 768 output, 24 fps, 192 frames, four
inference steps, `flow_shift=12` and `audio_flow_shift=3.0`. The DiT
validation covers 103,359 tokens, 50 layers and 56 heads. The attention
configuration uses RF-v3 with `sparsity=0.8` and
`start_step=0, end_step=0`. LO and encoder caches are off, and
`torch.use_deterministic_algorithms(True)` is enabled. The per-arm deploy
config selects the attention backend, communication dtype and pipeline
toggles.

### Procedure

The [complete four-scenario test procedure](test-procedure.md) contains
container creation, pinned source and operator preparation, environment
variables, separate Mix/MXFP8 launches on 8/16 NPUs, the multipart request,
and measurement and output checks. Its official-style CLI launches use the
complete diffusion pipeline with inline attention configuration and require
no external deployment JSON file. The four [deployment configurations](deploy/)
retain the archived two-stage settings with distinct public connector names.
The historical measurements below belong to that two-stage path; the
simplified launches have passed configuration checks but have not been timed.
The reference video/audio and the experiment's diagnostic adapters are not
bundled; the procedure identifies those dependencies and separates the manual
inference instructions from the archived timing results.

1. Submit the frozen primary U8 and scaling plans through `npuq`. Each
   stage starts the pinned image with its assigned NPUs, host networking,
   private IPC and 64 GiB of shared memory. The launcher maps the assigned
   devices into the container and uses the scheduler-assigned service port.
2. Apply the frozen source overlay and deploy config for the stage, start
   `vllm-omni serve`, and wait for the service to be ready. The deployment
   uses `ulysses_degree=8` and `allgather_degree=1` or `2`.
3. Send the same multipart request to `POST /v1/videos/sync` with the text
   and the two `input_references` parts. Each stage validates two full
   warmups before collecting three formal samples.
4. Verify HTTP 200, nonempty MP4, media properties, and the expected rank,
   attention geometry and communication path. Compare each formal output
   SHA256 with the second warmup for its stage.
5. Use the primary run for DiT timing and a separate full-model run for
   A2A event timing. Clean up each stage's service and container at the end
   of the stage.

### Expected output and observed result

The validator expects an eight-second MP4 with H.264 video at 1344 × 768,
24 fps and 192 frames, and AAC audio at 32 kHz. All 23 primary stages
passed, with 46 warmups and 69 formal requests. All 13 bandwidth
configurations passed, with 26 warmups and 39 formal requests. The
accepted DiT, A2A and paired scaling results are available in the
[performance report](README.md).

### Archived HTTP end-to-end request times

These values are the median of three formal client wall-clock samples
per stage. The client timer runs from opening the request to receiving
and writing the MP4 body. U8 values use the primary 8-card window, with
the first serial BF16 control (C1) for row 5. CP2 × U8 values use the
16-card stages of the primary scaling window. Across the 69 formal
requests, individual HTTP times ranged from 33.3714 to 41.5052 seconds.

| Configuration | Mix HTTP E2E (s) | MXFP8 HTTP E2E (s) |
| --- | ---: | ---: |
| 1. Native Omni, U8 | 39.1024 | Unsupported |
| 2. SD, U8, quantized communication | 40.1136 | 41.2776 |
| 3. SD, U8, quantized communication, A+B | 38.8296 | 39.9590 |
| 4. SD, CP2 × U8, quantized communication, A+B | 33.8870 | 34.7211 |
| 5. SD, U8, BF16 communication | 38.9836 | 40.4591 |
| 6. SD, U8, BF16 communication, A+B | 38.4106 | 39.7721 |
| 7. SD, CP2 × U8, BF16 communication, A+B | 33.3813 | 34.6719 |

## 4.3 Output validation

Same-configuration repeatability passed. Every formal MP4 matched its
stage's second warmup. For each of the 13 supported configurations, the
bandwidth rerun also matched the corresponding primary MP4 SHA256, MD5
and media properties. These checks establish file repeatability and
format conformance for the fixed request. Cross-configuration accuracy
and visual quality remain unassessed for this retest. [Validation evidence](verification.json)
