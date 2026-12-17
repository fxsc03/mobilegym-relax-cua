# MobileGym++ GRPO

在一台 Linux GPU 机器上，用 Relax 训练 Qwen3.5-9B 做 MobileGym 手机任务。每个 episode 从任务起点开始，模型可用截图、GUI 动作和当前应用开放的 tools。任务 verifier 给出 0/1 奖励，GRPO 在同题组内计算相对优势。默认每个更新采 8 道题，每题 8 条轨迹。

## 迁移到新机器

准备仓库、约 2 GiB 的数据包、Qwen3.5-9B 基座权重和兼容的 Relax 训练镜像。

| 内容 | 获取方式 |
| --- | --- |
| 代码 | 从你的 Git 远端 clone。仓内包含 MobileGym++、Relax、Megatron Core/Bridge 和训练接入代码，源码版本见 [source-revisions.json](source-revisions.json)。 |
| 训练任务、判分数据和前端素材 | 复制 [data-bundle.json](data-bundle.json) 中的 tar.gz 数据包。安装时会核对 SHA-256。默认训练使用 512 题，评测使用仓库内置的 MobileGym 官方测试集。 |
| MobileGym CDN | 安装时下载发布的 CDN 数据。目标机器无法下载时，复制现成的 mobilegym-data.tar.gz 并配置 MOBILEGYM_DATA_TARBALL。 |
| 模型 | 把完整的 Qwen3.5-9B Hugging Face 权重放在 MODEL_DIR/Qwen3.5-9B。 |
| GPU 运行时 | 优先复用同版本的训练镜像。当前环境为 Python 3.12、CUDA 12.9、8 张 NVIDIA H20，实际依赖版本见 [runtime-reference.json](runtime-reference.json)。镜像应提供可用的 PyTorch、Ray、SGLang、NCCL 和 GPU 扩展。 |

在兼容的 Ubuntu 训练镜像中准备系统命令。已有这些命令时可以直接配置仓库。

```bash
apt-get update
apt-get install -y git curl rsync nginx openssl util-linux python3-venv fontconfig
```

在目标机 clone 后，把数据路径填入 .cua-env。以 root 启动时，可将仓库放在 /opt 等 Nginx worker 可访问的目录下。

```bash
REPO_URL='git@你的Git服务器:项目/mobilegym-relax-cua.git'
git clone "$REPO_URL" /opt/mobilegym-relax-cua
cd /opt/mobilegym-relax-cua
cp .cua-env.example .cua-env
```

如果只拿到了 Git bundle，也可以将 git clone 的远端地址换成本地 .bundle 文件路径。

编辑 .cua-env 中的 MODEL_DIR、CUA_DATA_ARCHIVE 和 MOBILEGYM_BASE_PYTHON。后者指向训练镜像里已安装 Torch、Ray、SGLang 的 Python，当前镜像使用 /opt/venv/bin/python3。容器运行时需要可用 GPU 和足够的 /dev/shm。可把 CUA_WORK_DIR 指到持久盘存放运行目录、轨迹、环境日志和 checkpoint。

```bash
./cua.sh setup
./cua.sh env-start
./cua.sh smoke-env
./cua.sh check
```

setup 安装 MobileGym 依赖、Chromium 和手机截图使用的 Noto Sans SC 字体，构建前端。手机服务启动时会用 Chromium 实际绘制“中文微信”检查字形。若 Linux 缺 Chromium 系统库，用安装出来的 Python 运行 python -m playwright install-deps chromium。smoke-env 会实际创建手机会话、运行笔记工具并检查任务奖励。check 还会检查权重、GPU 数量和 CUDA RMSNorm。只验手机服务时运行 ./cua.sh check --env-only。

## 启动训练

首次在目标机上可先验证一个较小的更新，再跑完整设置。

```bash
./cua.sh prepare grpo-smoke --steps 1 --groups 2 --samples 2 --max-steps 2 --no-eval --no-checkpoints
./cua.sh train grpo-smoke

./cua.sh prepare grpo-50 --steps 50
./cua.sh train grpo-50
./cua.sh status grpo-50
```

`prepare` 按指定种子生成训练顺序和评测 Parquet。单机 B300 从 OpenMobile-Data-v2 的 2,347 道训练题中采样，固定的 128 道留出题每 25 次更新评测一次，每题 1 条轨迹，默认 hybrid，使用题目自身的评测动作预算。起点评测可用 `--eval-before-train` 添加，`--no-eval` 可关闭评测。两份 ID 清单在 [om2rl-holdout128](cua/configs/om2rl-holdout128)。使用其他训练清单时，可用 `--heldout-ids` 指定评测集，省略时沿用官方 256 题。32 卡环境下，用 `./scripts/train-32gpu.sh RUN` 启动已经准备好的运行。

`prepare --passrate-ema` 从完整训练清单在线选题。每题首次采样前估计通过率为 0.5，只从全池探索抽到。此后每抽到一整组，按 `0.7 × 旧估计 + 0.3 × 本组通过率` 更新。每次抽题有 70% 概率优先从 EMA 在 [0.15, 0.75] 的已观测题中抽，30% 从全训练池抽。优先池为空时从全池抽。训练只接收 8 条有效轨迹中同时有成功和失败的组，过滤后继续补采，直至凑齐目标组数。逐组抽样和过滤记录位于运行目录的 `passrate/groups/`。

训练日志和轨迹在 `work/runs/`，每轮评测指标还会写入该 run 的 `metrics/heldout-eval.jsonl`，其中 `completed_updates` 表示评测前已完成的训练更新数。TensorBoard 日志在各 run 的 `tensorboard/`，单机 B300 每次更新结束便写一份 Megatron checkpoint 到云盘 `fengxiaoshi/mobilegym-checkpoints/<run>/megatron/`，只保留最新成功写入的一份。其他环境默认每 10 步及训练结束写入 `work/checkpoints/`。

MobileGym 官方测试集中的 `CleanObsoleteHandoffFiles` 定义来自 [上游固定版本](https://github.com/Purewhiter/mobilegym/blob/5fbd3f34be0e9780ae4b1e9d5089963ddbd05d38/bench_env/task/file_manager/defs/CleanObsoleteHandoffFiles.py)。

如果使用 ClearML，在 .cua-env 设置 USE_CLEARML=1、CLEARML_PROJECT 和本机已有的 CLEARML_CONFIG_FILE。模型采样由 Relax 在训练机上运行的 SGLang 提供。

本机 `MOBILEGYM_CLEARML_PROFILE=train-05-dapo` 将可比标量写入 `fengxiaoshi/mobilegym`，指标名取自 `mobile_agent/train-05-dapo-full-r1`。主要评测曲线是 `mobilegym_heldout/heldout_pass_rate`，横轴是已完成更新数。原生 `eval/heldout128` 横轴是从零开始的 rollout ID。基线的动态过滤计数仅在实际启用相应过滤器时上报。

在 `prepare` 时加 `--verifier-repair` 可启用 OM2 训练任务的在线 verifier 修复。训练机的独立 CPU 进程加载起点 Qwen3.5-9B，以推理模式读取题面和同通道成功轨迹之间的业务字段分歧。首版接受笔记、待办、闹钟、日历和微信中可由题面独立绑定的目标字段。程序在真实成功终态上验证核心字段变异、无关 ID 变异和原始判分。通过验收的规则存入本次运行目录，同组所有轨迹在计算 GRPO advantage 前统一重算二元奖励。官方评测使用原始 verifier。

`prepare --verifier-goal-audit` 启用题面与 verifier 的对照检查。冻结 9B 会看到旧规则、各轨迹新增的受支持业务对象、原奖励和断言结果，以及单独改变一个字段后旧规则仍给 1 分的回放结果。在原判通过的轨迹上逐一改动可识别的新增业务字段。至少一次单字段改动仍获旧判通过时，才调用 9B 判断该字段是否属于任务要求。全组取值一致时也会检查。程序从题面独立绑定目标，回放真实终态，再单独改变目标字段和无关 ID 验收。微信正文字面量绑定到本次新发的文本消息，有指定收件人时在该会话内校验。此模式需要运行本版本的 envserver 以收集原判失败的轨迹。

`repair/groups` 记录每组的候选处理结果及修复前后奖励，`repair/patches` 保存已接纳规则，`repair/metrics` 保存每步统计。ClearML 中的 `repair/` 指标包括触发诊断的组数、模型调用和 token 数、通过验收的补丁数、被降分的轨迹数以及两版奖励通过率。

训练结束后可用 ./cua.sh env-stop 停掉本 checkout 启动的手机服务。可以让 Codex 打开这份 checkout，根据本机路径执行上述命令和读日志。

## 单机 8 卡 B300

从 `.cua-env.b3008.example` 复制出独立的 `.cua-env.b3008`，配置本机地址、Python、模型和手机池；不要沿用其他集群的 Dashboard 地址。若迁移后 `dist` 指向旧机器 `/tmp`，在本机运行目录复制 MobileGym 源码并重建前端，将 `MOBILEGYM_REPO` 指向该副本，避免影响仍在使用共享源码的其他机器。

```bash
CUA_ENV_FILE="$PWD/.cua-env.b3008" ./cua.sh env-start
CUA_ENV_FILE="$PWD/.cua-env.b3008" ./cua.sh check --env-only
CUA_ENV_FILE="$PWD/.cua-env.b3008" ./cua.sh smoke-env
./scripts/train-8gpu-b300.sh --smoke b3008-smoke-唯一名称
```

本机镜像的 Torch 使用 CUDA 13.0。配置显式设置 `CUDA_HOME` 和 `CUDA_PATH` 到 `/usr/local/cuda-13.0`，避免自动发现的 pip nvcc 13.4 与另一版本头文件混用。CUDA 预检包含带序列边界的 GDN 前向、反向和有限梯度检查。

脚本默认 TP2 训练、TP1 采样、关闭激活重计算，训练 token 预算为每卡 32768，logprob 预算为每卡 65536。采样上下文上限默认与训练 token 预算一致（32768）。可用 `TRAIN_TP`、`ROLLOUT_TP`、`TRAIN_RECOMPUTE=full` 和对应 token 环境变量覆盖。冒烟和正式训练共用 `prepare` 的采样默认值，每次更新 8 题、每题 8 条轨迹（GBS=64）。冒烟为 2 次更新，每条轨迹最多 8 个动作，跳过评测和 checkpoint。正式训练先使用同一个配置文件 `prepare`，再将 run 名传给脚本。

训练前停止本机占卡并确认 GPU 已释放，结束后使用根目录 `gpu_keepalive_ray.py --expected-gpus 8` 恢复本机占卡。核对新 Job 为 RUNNING，健康记录覆盖本机 8 卡后记录 Dashboard、Job ID 和日志路径。

2026-11-26 在本机 8 张 B300 上完成 `b3008-grpo-smoke-r4-20261126`：2 次优化器更新、64 条轨迹，环境错误为 0，Ray Job 为 SUCCEEDED。手机任务、中文渲染、前端源码构建与 GDN 前向/反向均已验证。每步训练的最大 PyTorch reserved 峰值为 170.65 GiB；此结果仅覆盖 8 动作冒烟，正式长轨迹需另验显存。配置、指标和恢复后的占卡健康记录见 `work/runtime-b3008/validation-report.json`。

训练需要统一覆盖每题动作预算时，用 `prepare --task-max-steps 55 --max-steps 0`；`--max-steps` 单独使用仅为默认预算的上限。实际预算会写入每条 rollout 的 `max_steps` 字段，评测仍使用各自预算。训练启动器支持 `SYSMON_INTERVAL=5` 提高 GPU 采样频率；`python scripts/profile-run.py work/runs/RUN` 按实际采样/更新周期生成 CSV 和 JSON，排除首轮采样前初始化时间。
