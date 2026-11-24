# MobileGym++ GRPO

在一台 Linux GPU 机器上，用 Relax 训练 Qwen3.5-9B 做 MobileGym 手机任务。每个 episode 从任务起点开始，模型可用截图、GUI 动作和当前应用开放的 tools。任务 verifier 给出 0/1 奖励，GRPO 在同题组内计算相对优势。默认每个更新采 8 道题，每题 8 条轨迹。

## 迁移到新机器

准备仓库、约 2 GiB 的数据包、Qwen3.5-9B 基座权重和兼容的 Relax 训练镜像。

| 内容 | 获取方式 |
| --- | --- |
| 代码 | 从你的 Git 远端 clone。仓内包含 MobileGym++、Relax、Megatron Core/Bridge 和训练接入代码，源码版本见 [source-revisions.json](source-revisions.json)。 |
| 训练任务、判分数据和前端素材 | 复制 [data-bundle.json](data-bundle.json) 中的 tar.gz 数据包。安装时会核对 SHA-256。默认训练使用 512 题，heldout 使用另外 10 题。 |
| MobileGym CDN | 安装时下载发布的 CDN 数据。目标机器无法下载时，复制现成的 mobilegym-data.tar.gz 并配置 MOBILEGYM_DATA_TARBALL。 |
| 模型 | 把完整的 Qwen3.5-9B Hugging Face 权重放在 MODEL_DIR/Qwen3.5-9B。 |
| GPU 运行时 | 优先复用同版本的训练镜像。当前环境为 Python 3.12、CUDA 12.9、8 张 NVIDIA H20，实际依赖版本见 [runtime-reference.json](runtime-reference.json)。镜像应提供可用的 PyTorch、Ray、SGLang、NCCL 和 GPU 扩展。 |

在兼容的 Ubuntu 训练镜像中准备系统命令。已有这些命令时可以直接配置仓库。

```bash
apt-get update
apt-get install -y git curl rsync nginx openssl util-linux python3-venv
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

setup 安装 MobileGym 依赖和 Chromium，构建前端。若 Linux 缺 Chromium 系统库，用安装出来的 Python 运行 python -m playwright install-deps chromium。smoke-env 会实际创建手机会话、运行笔记工具并检查任务奖励。check 还会检查权重、GPU 数量和 CUDA RMSNorm。只验手机服务时运行 ./cua.sh check --env-only。

## 启动训练

首次在目标机上可先验证一个较小的更新，再跑完整设置。

```bash
./cua.sh prepare grpo-smoke --steps 1 --groups 2 --samples 2 --max-steps 2 --no-eval --no-checkpoints
./cua.sh train grpo-smoke

./cua.sh prepare grpo-50 --steps 50
./cua.sh train grpo-50
./cua.sh status grpo-50
```

prepare 按指定的随机种子生成训练顺序和评测 Parquet。可以通过 --train-ids、--heldout-ids、--registry 换题。默认每 10 个更新做一次 heldout，每题 5 条完整轨迹，启动时也评测一次。训练日志和轨迹在 work/runs/，TensorBoard 日志在各 run 的 tensorboard/，Megatron checkpoint 默认在 work/checkpoints/。默认每 10 步及训练结束保存 checkpoint，并保留最新一份。

如果使用 ClearML，在 .cua-env 设置 USE_CLEARML=1、CLEARML_PROJECT 和本机已有的 CLEARML_CONFIG_FILE。模型采样由 Relax 在训练机上运行的 SGLang 提供。

训练结束后可用 ./cua.sh env-stop 停掉本 checkout 启动的手机服务。可以让 Codex 打开这份 checkout，根据本机路径执行上述命令和读日志。
