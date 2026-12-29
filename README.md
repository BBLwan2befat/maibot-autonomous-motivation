# 自主动机 (Autonomous Motivation)

让麦麦（MaiMai）从群聊与私聊的日常互动中自主生成、演化并消费自己的动机，形成自然连续的内在好奇心与行动内驱力。

- **插件 ID**：`github.bblwan2befat.autonomous-motivation`
- **兼容性**：MaiBot `>= 1.4.0` / `maibot-plugin-sdk >= 2.20.0`（Maisaka 架构 + WebUI Schema v2）
- **额外依赖**：无（仅使用 Python 标准库与宿主内置 SDK）
- **开源协议**：[GPL-3.0-or-later](./LICENSE)

## 核心特性

1. **双层作用域与严格隐私边界**
   - **会话局部动机 (`session`)**：严格绑定真实 `stream_id`（群聊或私聊），展示可读群名或“xxx的私聊”。
   - **全局兴趣动机 (`global`)**：跨会话沉淀麦麦的长期兴趣；默认 `allow_private_to_global = false`，私聊内容不会通过提炼、归纳或工具直接创建或修改全局池。
   - **严格会话隔离与可选跨群定向 (`target_stream`)**：默认 `allow_cross_session_targeting = false`，LLM 工具仅可见、可操作当前会话；即便管理员显式开启 `allow_cross_session_targeting`（建议同时配置 `cross_session_target_stream_ids` 白名单），也**严禁**任何会话枚举或操作其他用户的私聊。WebUI 管理员页面不受该限制影响。

2. **高可靠全链路融合**
   - **观察 Hook**（`chat.receive.after_process` / `send_service.after_send`）：异步记录消息活跃度与麦麦发言时间；按会话加锁 + 消息水位原子提交，防止并行提炼丢失新消息。
   - **原话锚定防脑补**：自动提炼新建会话局部动机时，强制校验 `source_excerpt` 必须锚定到近期 `<chat_log>` 中的真实发言原话片段，自动丢弃无原文支撑的脑补念头。
   - **遗忘 ≠ 删除（沉睡重燃）**：自然衰减或超期/容量淘汰的动机进入 `expired`（已淡忘沉睡）态而非硬删；在保留期内再次聊到相关关键词时，无锁命中并温和恢复回短暂活跃态（`proactive_ready=false`），以“忽然想起”语气自然注入 Planner 与 Replyer。
   - **自然上下文注入**（`maisaka.planner.before_request` / `maisaka.replyer.before_request`）：无锁读取不可变内存快照，在请求末尾追加独立 `UserMessageItem`，绝不改动 System Prompt 或既有历史项，保护 Prompt Prefix Cache。
   - **后台巡检与主动唤醒**：按每条动机自身的 `last_decayed_at` 独立衰减与过期归档；在免打扰时段外、静默窗口与冷却/每日上限均满足时调用 `maisaka.proactive.trigger`。所有自动/手动唤醒入口共享统一投递锁。
   - **WebUI v2 管理面板与首页卡片**：提供实时统计、活跃/归档/活跃度/演化日志标签页、类型分布图与手动创建表单；耗时扫描与巡检通过后台任务异步执行，避免 HTTP 超时。

## 安装方式

1. **从 GitHub 克隆到插件目录**：
   ```bash
   cd <MaiBot根目录>/plugins
   git clone https://github.com/BBLwan2befat/maibot-autonomous-motivation.git autonomous_motivation
   ```
   或从本仓库 Releases 下载源码压缩包，通过 WebUI「插件管理 → 从本地 ZIP 安装」上传。
2. **重启麦麦**或重载插件即可生效。

## 主要配置说明

| 配置项 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `plugin.enabled` | `true` | 插件总开关 |
| `scope.allow_private_to_global` | `false` | 是否允许私聊内容沉淀、写入或修改全局兴趣池（建议保持关闭） |
| `scope.allow_cross_session_targeting` | `false` | 是否允许 LLM 工具通过 `target_stream` 跨会话枚举或操作其他群聊（即便开启也严禁暴露或操作其他用户的私聊） |
| `scope.cross_session_target_stream_ids` | `[]` | 开启跨会话定向后允许的目标群聊 `stream_id` 白名单（留空表示允许所有未禁用群聊，建议显式填写） |
| `scope.allowed_stream_ids` / `blocked_stream_ids` | `[]` | 真实 `stream_id` 白/黑名单（可在 WebUI「聊天流活跃度」表格复制） |
| `extraction.message_threshold` | `12` | 累计多少条新消息触发异步提炼 |
| `extraction.min_extract_interval_seconds` | `300` | 同一会话两次提炼最小冷却秒数 |
| `extraction.require_source_grounding` | `true` | 自动提炼新建会话动机时强制校验 `source_excerpt` 锚定到聊天原话 |
| `injection.min_inject_intensity` | `0.25` | 对话注入最低强度（建议不低于 `expire_intensity_threshold`） |
| `proactive.enabled` | `true` | 是否允许基于高强度局部动机主动唤醒发言 |
| `proactive.min_idle_minutes` / `max_idle_hours` | `15` / `48` | 允许主动唤醒的会话静默时间窗口 |
| `proactive.max_daily_triggers` | `6` | 每日全局主动唤醒上限 |
| `proactive.quiet_hours_start` / `quiet_hours_end` | `23` / `8` | 免打扰时段（支持跨午夜；起止相同表示关闭免打扰） |
| `lifecycle.expire_intensity_threshold` | `0.15` | 自然衰减进入沉睡态的阈值 |
| `lifecycle.enable_dormant_recall` | `true` | 是否启用沉睡动机关键词重燃（聊到相关话题时忽然想起） |
| `lifecycle.dormant_retention_days` | `30` | 已淡忘沉睡动机保留可被关键词重新想起的天数 |
| `lifecycle.recall_revive_intensity` | `0.48` | 忽然想起时温和恢复活跃的初始强度 |
| `lifecycle.recall_ttl_hours` | `24` | 忽然想起后短暂保持活跃的小时数 |
| `lifecycle.recall_cooldown_hours` | `12` | 同一条沉睡动机两次被忽然想起的最小冷却小时数 |
| `llm.task_name` | `"utils"` | 提炼与归纳使用的宿主模型任务名（注意按需控制模型成本） |
| `llm.temperature` | `0.3` | 采样温度（结构化 JSON 提炼建议 0.2~0.4） |

## 隐私与成本提示

- 启用提炼后，近期聊天文本会通过宿主 `llm.generate` 发送给你在 `model_config.toml` 中为 `llm.task_name` 配置的模型；如需保护特定会话，请使用 `scope.blocked_stream_ids` 排除。
- 插件数据保存在宿主分配的插件数据目录（`ctx.paths.data_dir / "motivations.db"`，SQLite WAL 模式），所有数据库读写均在 `asyncio.to_thread(...)` 中执行。

## 聊天命令

`/motivation`（`/动机`）命令已声明 `permission="operator"`，并在插件内叠加纵深权限校验（仅允许本地操作员、`plugin.permission` 管理员或 `command_permissions` 中 `allow_users` 显式授权的用户，且拒绝插件代投递消息）。命令仅作用于当前会话（以及管理员可管理的全局兴趣），**禁止跨会话读取标题、修改状态或触发唤醒**。序号来自 `/motivation list` 的编号：

- `/motivation list`（或 `/动机`）：查看当前会话与全局动机
- `/motivation generate`：立即从当前聊天流提炼动机
- `/motivation trigger <序号|id>`：为当前会话局部动机投递主动唤醒任务
- `/motivation done <序号|id>`：标记完成
- `/motivation pause [序号|id]` / `/motivation resume [序号|id]`：暂停或恢复
- `/motivation ignore <序号|id>`（兼容 `delete`）：忽略并归档
- `/motivation help`：显示帮助

## 开发与测试

```bash
uv run ruff check plugins/autonomous_motivation
uv run pytest plugins/autonomous_motivation/tests -v
```

## 开源协议

本项目基于 [GNU General Public License v3.0 or later](./LICENSE) 发布。
