# MobileGym++ GRPO

用 ./cua.sh 管理从任务起点采样的 GRPO 训练。新机器的环境、数据和模型配置见 README.md 与 .cua-env.example。

- 环境验证使用 ./cua.sh check --env-only 和 ./cua.sh smoke-env。训练准备使用 ./cua.sh prepare。
- train 会提交本机 Ray Job 并开始占用 GPU。根据用户要求选择 run 名、步骤和硬件；查看运行结果请先用 ./cua.sh status。
- 工作目录、模型、数据包、个人配置和日志放在 Git 之外。使用本机配置文件接入 ClearML。
