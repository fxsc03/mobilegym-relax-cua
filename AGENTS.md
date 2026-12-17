# MobileGym++ GRPO

用 ./cua.sh 管理从任务起点采样的 GRPO 训练。新机器的环境、数据和模型配置见 README.md 与 .cua-env.example。

- 环境验证使用 ./cua.sh check --env-only 和 ./cua.sh smoke-env。训练准备使用 ./cua.sh prepare。
- train 会提交本机 Ray Job 并开始占用 GPU。根据用户要求选择 run 名、步骤和硬件；查看运行结果请先用 ./cua.sh status。
- 在当前单机 8 卡 B300 上启动、结束或取消实验时，按上一级的 [GPU 保活规则](../AGENTS.md) 停止或恢复占卡程序。
- 工作目录、模型、数据包、个人配置和日志放在 Git 之外。使用本机配置文件接入 ClearML。
- 审计真实轨迹中的 verifier 假阳性时，使用中文界面修复后的 MobileGym++ Bench215，保留 hybrid 和 gui_only 的模式信息。

- 当前本机使用 `.cua-env.b3008` 与 `scripts/train-8gpu-b300.sh`；原 `.cua-env` 指向旧 32 卡集群，不可直接用于本机训练。

- 单机 B300 冒烟与正式 GRPO 共用训练准备入口的采样默认值，每次更新 8 组 × 每组 8 条轨迹（GBS=64）。用户另有要求时按新要求执行，并明确记录采样数。
- 本机 GRPO 默认启用 `--balance-data`。OpenMobile-Data-v2 按 `cua/configs/om2rl-holdout128/` 的固定清单分为 2,347 道训练题和 128 道评测题。每完成 25 次更新，在 `heldout128` 上每题评测一条轨迹。
- ClearML 对比基线为 `mobile_agent/train-05-dapo-full-r1`（`58017968389c4aaa9502fdd68804aa12`）。本机实验写入 `fengxiaoshi/mobilegym`，按 `cua/configs/train-05-dapo-scalars.json` 筛选实际可观测的标量。其他诊断留在本地。
