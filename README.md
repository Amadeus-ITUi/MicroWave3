# MicroWave3 V0（单步三端仿真）

本仓库实现：Linux 提交单步仿真任务 -> Relay Server 中转 -> Windows COMSOL Worker 执行 -> Linux 获取结果 txt。

## 目录
- `relay_server/`: 公网服务器代码（FastAPI + SQLite）
- `linux_client/`: Linux 端函数接口与 CLI
- `rl_trainer_linux/cli/single_step.py`: 文档约定的 CLI 入口
- `win_worker/`: Windows Worker（可接 COMSOL_Agent）
- `docs/部署手册_V0_单步三端.md`: 详细部署步骤（含端口清理命令）

## 快速入口
1. 先看部署手册：`docs/部署手册_V0_单步三端.md`
2. 服务器启动：`python3 relay_server/run_server.py --host 0.0.0.0 --port 18080`
3. Win 启动 Worker：`python win_worker/worker.py ...`
4. Linux 提交任务：`python3 linux_client/client.py ...`

## 连接巡检日志
Linux 与 Win 端均每 60 秒打印：
- `connection ok`
- `connection error: ...`
- `connection restored`

## 说明
- 当前协议无 token 鉴权（按你的要求）。
- 请求与结果均只传一份原始文本字段，避免重复传输导致超时。
