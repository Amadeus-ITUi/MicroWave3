# COMSOL-RL 三端系统设计文档（V0 单步仿真版）

## 1. 版本目标（V0）
- 只实现单步仿真，不实现多步链路。
- Linux 提交 3 个输入：初始温度 `txt`、加热角度、加热时间（秒）。
- Win 调用 COMSOL 完成 1 次仿真，返回结果 `txt` 给 Linux。
- 服务器只做最小中转与任务状态管理，保证简单高效。

## 2. 已确认约束
- Win 端部署根路径固定：`F:\XMX\microwave_worker`。
- 强化学习算法：`SAC`（本阶段先不进入训练闭环，仅打通单步仿真调用）。
- Win 端复用现有资产：
  - `microwave_comsol/COMSOL_Agent/*`
  - `microwave_comsol/Env/comsol/oven_env.mph`
  - `microwave_comsol/Env/temperature_cache/*`

## 3. 总体架构
```text
Linux Client  <->  Relay Server(122.51.42.209)  <->  Windows COMSOL Worker
```

- Linux Client：提供函数接口 + CLI，提交单步任务并落盘结果。
- Relay Server：任务入队、派发、状态查询、结果回传。
- Windows Worker：读取任务参数，调用 `COMSOLModel.run()`，返回结果。

## 4. 单步业务时序
1. Linux 读取 `initial_temp.txt`（用户指定路径）。
2. Linux 提交 `single_step_sim` 任务（文本 + 角度 + 时长）。
3. Win Worker 认领任务，写入临时初始文件并执行 COMSOL。
4. Win Worker 回传仿真结果 `temp.txt`。
5. Linux 拉取结果并写入用户指定输出路径。

## 5. 协议字段（参考历史版本并收敛）

### 5.1 Linux 对外接口字段（稳定）
- `angle_deg`：角度，范围 `[0, 360]`，支持小数。
- `heat_time_s`：时长（秒），范围 `(0, +inf)`，支持小数。
- `initial_file`：初始温度文本文件路径（Linux 本地）。
- `output_file`：结果温度文本落盘路径（Linux 本地）。

### 5.2 网络 payload 字段（服务内部，极简版）
请求 `task_type = single_step_sim`：
```json
{
  "schema_version": "single_step_sim_v2",
  "task_id": "uuid",
  "angle_deg": 72.5,
  "heat_time_s": 1.25,
  "initial_temp_text": "...txt内容...",
  "idempotency_key": "uuid"
}
```

结果：
```json
{
  "schema_version": "single_step_result_v2",
  "task_id": "uuid",
  "duration_s": 5.84,
  "result_temp_text": "...txt内容..."
}
```

错误：
```json
{
  "code": "ERR_COMSOL_SOLVE_FAILED",
  "message": "solver failed: ...",
  "retryable": true
}
```

## 6. 性能关键约束（解决你提到的超时问题）
- 禁止任何重复字段传输（禁止原文 + 压缩副本并存）。
- 请求只传 `initial_temp_text`（原始文本）。
- 结果只传 `result_temp_text`（原始文本）。
- 增加轻量状态查询接口，轮询不返回完整 payload/result，减少带宽占用。
- 仿真单步时长 `30-50s`，文件约 `800KB`，网络参数建议：
  - HTTP Keep-Alive（连接复用，避免频繁建连）。
  - `GET /tasks/{id}/status` 轮询间隔 `1.5-2.0s`。
  - `task lease_seconds` 建议 `120s`。
  - Linux `wait_timeout_s` 建议 `>= 180s`。
  - Nginx/网关 `client_max_body_size` 建议 `>= 5MB`，避免后续字段增长触发拒绝。

## 7. Linux 端规范（必须易用、可复用）

### 7.1 函数接口（供 SAC 和测试复用）
```python
def submit_single_step(
    initial_file: str,
    output_file: str,
    angle_deg: float,
    heat_time_s: float,
    *,
    relay_url: str,
    timeout_s: float = 120.0,
    retries: int = 5,
    poll_s: float = 1.0,
    wait_timeout_s: float = 1800.0,
    idempotency_key: str | None = None,
) -> dict:
    ...
```

返回结构最少包含：
- `task_id`
- `status`（`succeeded/failed`）
- `avg_temp`
- `duration_s`
- `output_file`
- `error`（失败时）

### 7.2 参数决策独立接口
```python
def choose_action(observation: dict) -> tuple[float, float]:
    """返回 (angle_deg, heat_time_s)"""
```

要求：
- `choose_action()` 与通信代码解耦。
- `submit_single_step()` 不包含策略逻辑，仅负责 I/O 与网络提交。

### 7.3 CLI 接口（人工测试）
```bash
python -m rl_trainer_linux.cli.single_step \
  --relay-url http://122.51.42.209:18080 \
  --initial-file /path/to/temp_initial.txt \
  --output-file /path/to/temp_result.txt \
  --angle-deg 72.5 \
  --heat-time-s 1.25
```

CLI 校验：
- `angle_deg` 必须在 `[0, 360]`。
- `heat_time_s` 必须大于 `0`。
- `initial_file` 必须存在可读。
- `output_file` 父目录不存在时自动创建。

## 8. Win 端规范（尽可能固定，兼容未来）

### 8.1 路径规范
- `COMSOL_PROJECT_ROOT = F:\XMX\microwave_worker`
- `COMSOL_MPH_FILE = F:\XMX\microwave_worker\microwave_comsol\Env\comsol\oven_env.mph`
- `WORK_TMP_DIR = F:\XMX\microwave_worker\work_tmp`

### 8.2 执行语义
- 每个任务创建独立临时目录：`work_tmp/task_<task_id>_<suffix>/`
- 将 `initial_temp_text` 写入 `temp_initial.txt`
- 调用：
  - `COMSOLModel(..., initial_temp_file=temp_initial.txt)`
  - `model.iteration = 0`
  - `model.run(sita=<angle_deg>, period=<heat_time_s>, save_copy=False)`（Win 端内部映射 `angle_deg -> sita`、`heat_time_s -> period`）
- 读取导出 `temp.txt` 并回传。

### 8.3 Win 端保持简单的边界
- 不在 Win 端做策略决策。
- 不在 Win 端持久化复杂业务状态。
- 只保留必要重试：COMSOL 断连/许可证异常时一次重启重试。

## 9. 服务器端规范（最小实现）
- 无 token 模式：不启用应用层 token/JWT/API Key 鉴权。
- `POST /api/v1/tasks`：创建任务（支持 `idempotency_key` 去重）。
- `GET /api/v1/tasks/claim`：Worker 拉取任务。
- `POST /api/v1/tasks/{id}/heartbeat`：任务租约续期。
- `POST /api/v1/tasks/{id}/result`：Worker 提交结果。
- `GET /api/v1/tasks/{id}/status`：轻量状态查询（给 Linux 轮询）。
- `GET /api/v1/tasks/{id}`：完整任务详情（完成后再拉全量）。

存储可先用 `SQLite(WAL)`，满足 V0 快速落地。
网络层最小安全约束：
- 仅开放 `18080`（Relay API）和 `22`（运维）。
- 安全组仅放行 Linux/Win 两个来源 IP。
- 禁止其他公网来源访问。

## 10. 鲁棒性与防中断
- Linux/Win HTTP 重试：指数退避（`1s, 2s, 4s, ...`）。
- 任务租约超时自动回队，防 Worker 异常退出导致任务丢失。
- `idempotency_key` 防止 Linux 重试导致重复执行。
- Worker 心跳 + 任务心跳双通道，支持断线重连后继续处理。
- 连接状态巡检（新增强制项）：
  - Linux 客户端每 `60s` 执行一次连接检查（`GET /health` 或 `GET /api/v1/ping`）。
  - Win Worker 每 `60s` 执行一次连接检查（同上）。
  - 任一检查失败时，终端立即打印告警日志：时间、节点、错误原因。
  - 连续失败恢复后，终端打印恢复日志（`connection restored`）。
  - 检查线程与任务执行线程解耦，避免阻塞仿真任务。

## 11. 验收标准（V0）
- 单步链路稳定打通：Linux -> Server -> Win -> Server -> Linux。
- 连续 100 次单步任务成功率 >= 98%（含自动重试后成功）。
- 不再出现“因重复上传压缩副本导致提交超时”的问题。
- Linux 侧函数与 CLI 都可用，且输出路径可自定义。

## 12. 下一阶段（V1，非本次范围）
- 在 V0 单步接口稳定后，再扩展到多步闭环与 SAC 训练环境封装。
