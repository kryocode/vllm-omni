# A5 MiniMax-H3 Ref2VA 完整测试过程

本流程对应 2026-12-09 的 Omni PR #10352 + MindIE-SD PR #974/#1008 复测。
本分支用于发布测试说明；推理时应加载下文固定提交的源码。
硬件与软件版本见[环境记录](environment-and-validation.md)，历史结果见[性能报告](README.md)。

| NPU 数量 | 场景 | 注意力精度 | 量化通信 | 通算掩盖 | 输入 | 输出规格 | 线性度目标 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8（U8） | Ref2VA | Mix / Eagle | Q/K INT8、V FP8 | 打开 | 文本、参考视频、参考音频 | 1344×768、24 fps、192 帧、8 秒 | 8 卡对照 |
| 16（CP2×U8） | Ref2VA | Mix / Eagle | Q/K INT8、V FP8 | 打开 | 同上 | 同上 | >80% |
| 8（U8） | Ref2VA | MXFP8 / CANN | Q/K/V MXFP8 和 E8M0 scale | 打开 | 同上 | 同上 | 8 卡对照 |
| 16（CP2×U8） | Ref2VA | MXFP8 / CANN | Q/K/V MXFP8 和 E8M0 scale | 打开 | 同上 | 同上 | >80% |

这里的 Mix/MXFP8 指 RF-v3 注意力及对应的通信表示。四份部署配置均使用
`dtype=bfloat16`，没有设置 DiT 或 VAE 权重量化。注意力稀疏率为 80%，
`start_step=0`、`end_step=0`；开启通算掩盖、重排前置和注意力流水优化，
关闭 layerwise offload 和编码器缓存。DiT 固定 4 步，`seed=42`、
`flow_shift=12`、`audio_flow_shift=3.0`。

## 准备固定源码与模型

在目标服务器的工作目录准备源码。MindIE-SD 只需从官方仓获取三个固定提交，
按顺序合并；PR 的当前 head 可能已变化。`2570b6c8` 是测试机本地生成的合并提交，
不作为官方仓下载入口。

```bash
export WORK_ROOT=/path/to/ref2va-retest
export MODEL_STORE=/path/to/models
mkdir -p "$WORK_ROOT/sources" "$WORK_ROOT/inputs" "$WORK_ROOT/outputs"

git clone https://gitcode.com/Ascend/MindIE-SD.git \
  "$WORK_ROOT/sources/MindIE-SD"
(
  cd "$WORK_ROOT/sources/MindIE-SD"
  git fetch --no-tags origin \
    47efd24314f559282aeb6e045708e5013cd06c67 \
    87c32b39c3ca3042e81c19972da73809e98cdeca \
    8ebf2313a8ba54a1b51df8efc770c8885e107c61
  git switch -c ref2va-retest 47efd24314f559282aeb6e045708e5013cd06c67
  git merge --no-ff --no-edit 87c32b39c3ca3042e81c19972da73809e98cdeca
  git merge --no-ff --no-edit 8ebf2313a8ba54a1b51df8efc770c8885e107c61
  test "$(git rev-parse 'HEAD^{tree}')" = \
    3e6dba57cb19ef9358b7ad1b4dfea722ea261a38
)

git clone https://github.com/vllm-project/vllm-omni.git \
  "$WORK_ROOT/sources/vllm-omni"
git -C "$WORK_ROOT/sources/vllm-omni" fetch origin \
  457c21c6a69e1e84882b8c9c1ea13e48245bfe14
git -C "$WORK_ROOT/sources/vllm-omni" switch --detach \
  457c21c6a69e1e84882b8c9c1ea13e48245bfe14
```

从本报告所在的发布分支复制[四份部署配置](deploy/)到
`$WORK_ROOT/deploy/`，模型使用官方
[MiniMaxAI/MiniMax-H3 的 Ref2VA 权重](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/Ref2VA)。
`MODEL_ROOT` 应指向包含 `Ref2VA/`、`model_index.json` 等内容的模型根目录。
本轮没有加载额外 LoRA；本地 DiT 的 13 个分片文件名和大小、配置及索引哈希与官方仓一致，
大权重文件未全部做内容哈希，未固定下载时的官方模型 revision。

测试素材放到 `$WORK_ROOT/inputs/`：

| 文件 | 测试规格 / 标识 |
| --- | --- |
| [`prompt.txt`](inputs/prompt.txt) | 原始固定英文提示词，3,555 字符（含末尾换行）；全文见下方折叠内容 |
| `reference.mp4` | H.264，1344×768，24 fps，124 帧，视频轨约 5.17 秒；自带 32 kHz 双声道 AAC |
| `reference_audio.mp3` | 约 8.52 秒，44.1 kHz，双声道 MP3 |
| 参考视频 SHA256 | `5c9d33dfc517438c59e93da7b3d0b2a62e3cf69bc2adb7d1b2d33d7d8df7161f` |
| 参考音频 SHA256 | `2a48d447b343b38a2c504d5281a0c97c688db0ba87931ed9282c598bd6752454` |

原始提示词与[官方 Ref2VA 示例](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/scripts/readme/reproducible-768p-ref2va-request.sh)
的 prompt 正文一致，复测文件保留末尾换行。参考 MP3 可从该官方示例的第二个
`conditions[].uri` 获取，已核对其 SHA256 与本轮一致。该示例的参考 MP4
与本轮文件的 SHA256 不同，不能直接替代。本轮参考视频未随报告发布，也没有在本报告中
提供可核实的公共下载链接。获取同一素材后应检查上述 SHA256；替换素材会改变测试工作量。
原实验还加载了独立的原生 MXFP8 attention 扩展及 companion OPP vendor；
它们是下文 `MX_EXTENSION`、`MX_OPP_VENDOR` 的依赖，不是两个 SD PR 的替代品，
也未随本报告发布。

<details>
<summary>原始英文提示词（保存正文为 prompt.txt）</summary>

```text
subject_definitions:
<Subject 1> is the young man with short wavy blonde hair, wearing a bright pink suit jacket, matching pink trousers, an unbuttoned white shirt, and silver rings, holding a small black lamb in his arms in <Video 1>.
<Video 1> is the source video for the editing task.
<Audio 1> is the synchronized audio track of <Video 1>, providing the background music.
<Audio 2> is the voice timbre reference for <Subject 1>'s voice, containing a spoken male voiceover.

summary:
[video editing + audio reference + audio reuse] The target video is an edited version of <Video 1>. <Subject 1>, wearing a bright pink suit and holding a black lamb, stands in a grassy field with other white lambs in the background. The edit animates <Subject 1>'s face to speak the user-provided dialogue. <Audio 1> is partially reused as the continuous background music, while the target references the calm male voice timbre of <Audio 2> for <Subject 1>'s spoken lines.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - the man retains his identity, wavy blonde hair, pink suit, white shirt, accessories, and the black lamb he holds, with his mouth newly animated to speak.
<Video 1> (source video editing): fully_preserved - the original camera framing, warm golden hour lighting, grassy hill setting, and background white lambs are maintained while the central character is edited.
<Audio 1>: partially_copy - the atmospheric background music from <Audio 1> is reused in the target video, mixed beneath the newly added spoken dialogue.
<Audio 2>: reference - the target audio references the male voice timbre from <Audio 2> to generate <Subject 1>'s spoken dialogue.

detailed_description:
The target video is in realistic photographic style.
[Shot 1] The shot begins from the source <Video 1>, showing <Subject 1>, a young man with short wavy blonde hair, wearing a bright pink suit jacket, matching pink trousers, and a casually unbuttoned white shirt. He stands confidently in a sunlit green pasture, gently holding a small black lamb securely in his arms. The warm, golden hour lighting casts soft shadows across his face and the bright pink fabric of his suit. Behind him, several white lambs stand and graze on the rolling grassy hill against a clear, pale blue sky. The atmospheric background music from <Audio 1> plays continuously throughout the scene. <Subject 1> physically speaks, his mouth movements naturally syncing to the new dialogue, with his voice timbre referencing the calm male delivery from <Audio 2>. Looking thoughtfully forward, <Subject 1> (S1) speaks softly, <d>[English] Follow the wind, live free.</d> As he delivers the line, he subtly shifts his weight, cradling the resting black lamb while the camera slowly pushes in. <Subject 1> (S1) continues his thought, <d>[English] Leave worries behind, enjoy the moment.</d> Exactly as his voice stops, his lips meet in a relaxed, peaceful smile, and his jaw ceases speaking motion. He then turns his gaze slightly away toward the horizon, gently stroking the black lamb's fleece with his fingers as the camera holds on this tranquil, sunlit state through the end of the video.

overall_soundscape:
The soundscape consists of the continuous, atmospheric background music from <Audio 1>, overlaid with the clear, calm male dialogue spoken by the main character, referencing the voice timbre of <Audio 2>.

non_diegetic_music:
The atmospheric, sustained background music from <Audio 1> is reused as the continuous score, playing quietly beneath the spoken dialogue.
```

</details>

## 1. 创建并进入容器

在宿主机执行。以下按 8 卡场景展示；16 卡场景将 `NPU_IDS` 改成分配到的
16 张物理卡，每个测试阶段使用独立容器，顺序测试。共享服务器上的原复测由
`npuq` 分配卡和端口；手工复测也应先取得资源分配。

```bash
export WORK_ROOT=/path/to/ref2va-retest
export MODEL_STORE=/path/to/models
export CONTAINER=ref2va-a5-mix-u8
export IMAGE=quay.nju.edu.cn/ascend/vllm-omni:v0.34.0-a5@sha256:bbdea2430012beed06a28902da5875bf2c5380338768910b829a781e460d94a5
NPU_IDS=(0 1 2 3 4 5 6 7)

DEVICE_ARGS=()
for id in "${NPU_IDS[@]}"; do
  DEVICE_ARGS+=(--device "/dev/davinci${id}")
done

docker run --rm -d --name "$CONTAINER" \
  --network host --ipc private --shm-size 64g \
  "${DEVICE_ARGS[@]}" \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -e "WORK_ROOT=$WORK_ROOT" -e "MODEL_STORE=$MODEL_STORE" \
  -e "ASCEND_VISIBLE_DEVICES=$(IFS=,; echo "${NPU_IDS[*]}")" \
  -e "ASCEND_RT_VISIBLE_DEVICES=$(seq -s, 0 "$((${#NPU_IDS[@]} - 1))")" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /opt/tiger/ss_bin:/opt/tiger/ss_bin:ro \
  -v "$WORK_ROOT:$WORK_ROOT:rw" \
  -v "$MODEL_STORE:$MODEL_STORE:ro" \
  --entrypoint /bin/bash "$IMAGE" -lc 'sleep infinity'

docker exec -it "$CONTAINER" bash
```

`/opt/tiger/ss_bin` 是原测试机的媒体工具目录，其他机器可挂载自己的 FFmpeg/ffprobe
目录到同一容器路径。图中配置不需要额外挂载宿主机的 CANN toolkit；
编译和运行使用镜像内的 CANN 9.3.0。

## 2. 配置基础环境变量（容器内执行）

先基于集成源码构建原生插件和 AscendC 算子。下面是固定源码中存在的构建入口；
原测试的构建记录见[证据索引](verification.json)。按固定源码的
[安装指导](https://gitcode.com/Ascend/MindIE-SD/blob/47efd24314f559282aeb6e045708e5013cd06c67/docs/zh/installation.md)
准备构建依赖，保持表中的 torch/torch_npu/CANN 版本。

```bash
export MODEL_ROOT="$MODEL_STORE/MiniMax-H3@Ref2VA"
export SD_SDK="$WORK_ROOT/sources/MindIE-SD"
export OMNI_SRC="$WORK_ROOT/sources/vllm-omni"
export DEPLOY_DIR="$WORK_ROOT/deploy"
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_HOME_PATH="$ASCEND_TOOLKIT_HOME"
export ASCEND_COMPUTE_UNIT=ascend950
export PATH="/opt/tiger/ss_bin:/usr/local/python3.12.13/bin:$PATH"
source "$ASCEND_TOOLKIT_HOME/bin/setenv.bash"

(
  cd "$SD_SDK/build"
  bash ./build_ops.sh "$SD_SDK/build"
  bash ./build_plugin.sh "$SD_SDK/build"
)
test -s "$SD_SDK/mindiesd/plugin/libPTAExtensionOPS.so"
```

两个构建脚本分别生成 OPP vendors 和 `libPTAExtensionOPS.so`。配置加载路径，
优先使用这份源码和算子；镜像自带的 `mindiesd 3.3.0` 保留。

```bash
export MX_EXTENSION=/path/to/native-mxfp8/torch_ops_extension
export MX_OPP_VENDOR=/path/to/native-mxfp8/opp/vendor
test -d "$MX_EXTENSION" && test -d "$MX_OPP_VENDOR"
export QBSA_CUSTOM_OPS_PATH="$MX_EXTENSION"

# 让服务及 spawn 子进程都启用相同的确定性设置。
mkdir -p "$WORK_ROOT/runtime"
cat > "$WORK_ROOT/runtime/sitecustomize.py" <<'PY'
import torch
torch.use_deterministic_algorithms(True)
PY

export PYTHONPATH="$WORK_ROOT/runtime:$SD_SDK:$OMNI_SRC:$MX_EXTENSION:${PYTHONPATH:-}"
OPP_DIRS=("$SD_SDK"/mindiesd/ops/vendors/*/)
export ASCEND_CUSTOM_OPP_PATH="$(IFS=:; echo "${OPP_DIRS[*]}"):$MX_OPP_VENDOR:${ASCEND_CUSTOM_OPP_PATH:-}"
export LD_LIBRARY_PATH="$MX_OPP_VENDOR/op_api/lib:${LD_LIBRARY_PATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HCCL_NPU_SOCKET_PORT_RANGE=auto

python3 -c 'import mindiesd, vllm_omni; print(mindiesd.__file__); print(vllm_omni.__file__)'
```

打印的 Python 路径应分别指向 `SD_SDK`、`OMNI_SRC`。原测试还通过归档的
`register_native_mx.py` 注册原生 MXFP8 扩展，并通过 DiT census/epoch adapters
采集全 rank 计时和通信证据；手工复测需要按该扩展的接口完成注册。
上述最小 `sitecustomize.py` 只设置确定性，不能替代这些诊断和注册适配器。
不要把未加载同一原生算子路径的测试结果直接对照为同一路径的性能。

## 3. 场景一：Ref2VA Mix（8 卡，U8）

Q/K INT8、V FP8 量化通信，通算掩盖打开。使用 RF-v3 Mix/Eagle 后端，
`ulysses_degree=8`、`allgather_degree=1`。输入与输出采用本文统一规格。
该场景是同精度 16 卡场景的对照。

```bash
export PORT=19170
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEPLOY_CONFIG="$DEPLOY_DIR/mix_row3.json"

vllm-omni serve "$MODEL_ROOT" \
  --omni --trust-remote-code --dtype bfloat16 \
  --deploy-config "$DEPLOY_CONFIG" \
  --stage-init-timeout 1800 --init-timeout 1800 \
  --port "$PORT"
```

服务就绪后，在配置了[公共请求函数](#7-公共请求与输出验收)的另一个终端执行：

```bash
export PORT=19170
run_ref2va mix_u8
```

## 4. 场景二：Ref2VA Mix（16 卡，CP2×U8）

Q/K INT8、V FP8 量化通信，通算掩盖打开。使用 RF-v3 Mix/Eagle 后端，
`ulysses_degree=8`、`allgather_degree=2`。按步骤 1 创建独立的 16 卡容器，
并重新执行步骤 2 的环境配置。相对场景一的线性度目标为 **>80%**。

```bash
export PORT=19171
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export DEPLOY_CONFIG="$DEPLOY_DIR/mix_row4.json"

vllm-omni serve "$MODEL_ROOT" \
  --omni --trust-remote-code --dtype bfloat16 \
  --deploy-config "$DEPLOY_CONFIG" \
  --stage-init-timeout 1800 --init-timeout 1800 \
  --port "$PORT"
```

另一个终端发起完整预热和正式测试：

```bash
export PORT=19171
run_ref2va mix_cp2_u8
```

## 5. 场景三：Ref2VA MXFP8（8 卡，U8）

Q/K/V MXFP8 及 E8M0 scale 量化通信，通算掩盖打开。使用 RF-v3 MXFP8/CANN
后端，`ulysses_degree=8`、`allgather_degree=1`。按步骤 1 创建独立的 8 卡容器，
并配置步骤 2 的环境。该场景是同精度 16 卡场景的对照。

```bash
export PORT=19172
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEPLOY_CONFIG="$DEPLOY_DIR/mxfp8_row3.json"

vllm-omni serve "$MODEL_ROOT" \
  --omni --trust-remote-code --dtype bfloat16 \
  --deploy-config "$DEPLOY_CONFIG" \
  --stage-init-timeout 1800 --init-timeout 1800 \
  --port "$PORT"
```

另一个终端发起完整预热和正式测试：

```bash
export PORT=19172
run_ref2va mxfp8_u8
```

## 6. 场景四：Ref2VA MXFP8（16 卡，CP2×U8）

Q/K/V MXFP8 及 E8M0 scale 量化通信，通算掩盖打开。使用 RF-v3 MXFP8/CANN
后端，`ulysses_degree=8`、`allgather_degree=2`。按步骤 1 创建独立的 16 卡容器，
并配置步骤 2 的环境。相对场景三的线性度目标为 **>80%**。

```bash
export PORT=19173
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export DEPLOY_CONFIG="$DEPLOY_DIR/mxfp8_row4.json"

vllm-omni serve "$MODEL_ROOT" \
  --omni --trust-remote-code --dtype bfloat16 \
  --deploy-config "$DEPLOY_CONFIG" \
  --stage-init-timeout 1800 --init-timeout 1800 \
  --port "$PORT"
```

另一个终端发起完整预热和正式测试：

```bash
export PORT=19173
run_ref2va mxfp8_cp2_u8
```

## 7. 公共请求与输出验收

在请求终端定义以下函数，`MODEL_ROOT` 必须与服务的容器内模型路径一致。
将报告中的 [`prompt.txt`](inputs/prompt.txt) 复制到工作目录的 `inputs/` 下。
每个配置执行 **2 次完整预热＋3 次正式请求**，预热也使用 4 步、8 秒规格。
`prompt` 字段直接读取文件内容，保留原始末尾换行。

```bash
export WORK_ROOT=/path/to/ref2va-retest
export MODEL_ROOT=/path/to/models/MiniMax-H3@Ref2VA
export PROMPT_FILE="$WORK_ROOT/inputs/prompt.txt"
export REF_VIDEO="$WORK_ROOT/inputs/reference.mp4"
export REF_AUDIO="$WORK_ROOT/inputs/reference_audio.mp3"

run_ref2va() {
  local scene="$1"
  local output="$WORK_ROOT/outputs/$scene"
  local phase
  test -s "$PROMPT_FILE" && test -s "$REF_VIDEO" && test -s "$REF_AUDIO" || return 1
  mkdir -p "$output"
  curl -fsS "http://127.0.0.1:$PORT/health" || return 1

  for phase in warmup1 warmup2 formal1 formal2 formal3; do
    curl --fail-with-body -sS --max-time 1800 \
      -D "$output/$phase.hdr" -o "$output/$phase.mp4" \
      -w '%{http_code} %{time_total}\n' \
      -H 'Accept: video/mp4' \
      -F "model=$MODEL_ROOT" \
      -F "prompt=<$PROMPT_FILE" \
      -F 'width=1344' -F 'height=768' \
      -F 'fps=24' -F 'num_frames=192' \
      -F 'num_inference_steps=4' \
      -F 'flow_shift=12' -F 'seed=42' \
      -F 'extra_params={"task":"ref2va","duration":8.0,"aspect_ratio":"16:9","audio_flow_shift":3.0}' \
      -F "input_references=@${REF_VIDEO};type=video/mp4" \
      -F "input_references=@${REF_AUDIO};type=audio/mpeg" \
      "http://127.0.0.1:$PORT/v1/videos/sync" \
      > "$output/$phase.http_time.txt" || return 1
  done
}
```

端口为示例值，实际使用分配到的空闲端口。先确认服务 `/health` 就绪再调用函数。
请求终端的 curl 需支持 `--fail-with-body`。

检查每次请求为 HTTP 200，MP4 非空并可完整解码：

```bash
# SCENE 与上面 run_ref2va 的参数相同，例如 mix_u8。
export SCENE=mix_u8
for phase in warmup1 warmup2 formal1 formal2 formal3; do
  file="$WORK_ROOT/outputs/$SCENE/$phase.mp4"
  ffprobe -v error -count_frames -show_streams -show_format -of json "$file"
  ffmpeg -v error -xerror -i "$file" -f null - || break
done
sha256sum "$WORK_ROOT/outputs/$SCENE/"*.mp4
```

验收规格为 H.264、1344×768、24 fps、192 帧，容器时长与 8 秒相差不超过
0.05 秒；音频为 AAC、32 kHz、双声道。原复测还检查每个配置的三次正式
MP4 SHA256 与其第二次预热一致，以及全 rank、103,359 tokens、50 层、
56 heads 和对应通信路径。此处的 103,359 是 DiT 实际序列长度，不是文本 tokenizer
的 token 数。不同量化和并行配置之间的数值精度与视觉质量未完成验收。

## 8. 计时、线性度与清理

- **DiT 耗时**：每个正式请求取各 rank 同步计量的 4 步 DiT 累计耗时最大值，
  再取三次正式请求的中位数。原测试使用归档 census/epoch adapters，
  上述 curl 的 `time_total` 只记录 HTTP 端到端耗时，不能替代 DiT 耗时。
- **线性度**：按同精度的 `U8 → CP2×U8 → U8` 顺序复测，先后两组 U8
  中位数的均值作为 `T8`，16 卡中位数作为 `T16`；
  扩展比 `S=T8/T16`，线性度 `L=S/2×100%`。每次切换均启动独立服务，
  做两次完整预热及三次正式请求；恢复 U8 时使用新的容器名和输出目录名。
- **A2A 带宽**：使用独立诊断轮次采集，不以诊断轮次的 DiT 计时替代主性能结果。
  有效发送带宽的设备事件、字节统计及排除 self traffic 的口径见[性能报告](README.md)。
- **清理**：每阶段完成后结束服务，从宿主机执行 `docker stop "$CONTAINER"`；
  等待服务和 NPU 资源释放，再进入下一阶段。

四个场景对应历史报告中量化通信、A+B 开启的配置。下面使用同窗 U8 对照，
不是把另一个独立窗口的 8 卡耗时用于计算扩展比：

| 场景 | DiT（秒） | 线性度实测 | >80% 目标 |
| --- | ---: | ---: | --- |
| Mix，8 卡 U8 | 12.2261 | — | 对照 |
| Mix，16 卡 CP2×U8 | 7.5896 | 80.55% | 达到 |
| MXFP8，8 卡 U8 | 13.6887 | — | 对照 |
| MXFP8，16 卡 CP2×U8 | 8.6435 | 79.18% | 未达到 |

MXFP8 的 80.52% 是另一组 **BF16 通信**配置的结果，不属于本文四个量化通信场景。
本次文档同步没有重新执行模型推理；以上数字来自已验收的历史复测记录。
