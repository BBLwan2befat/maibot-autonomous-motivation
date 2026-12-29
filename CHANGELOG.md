# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 风格记录变更。

## [1.1.0] - 2026-12-29

### 主要功能
- 新增「原话锚定」防脑补校验（`extraction.require_source_grounding`，默认开启）：自动提炼新建会话局部动机时，校验 `source_excerpt` 必须锚定到近期 `<chat_log>` 真实发言正文片段，过滤无原文支撑的脑补念头。
- 新增「遗忘 ≠ 删除，聊到关键词时忽然想起」（`lifecycle.enable_dormant_recall`，默认开启）：衰减或超期/容量淘汰进入 `expired` 的动机作为「已淡忘沉睡」保留；在保留期内同会话（或全局池）再次聊到相关关键词时，无锁命中并温和恢复为短暂活跃态（`proactive_ready=false`），记录 `recalled`（忽然想起）演化日志。
- Planner 与 Replyer 上下文注入新增独立的「忽然想起」小节并自动与活跃列表去重，保持原有尾部 Item 与确定性 `item_id` 协议不变。

### 细节
- `models.py`：`STATUS_LABELS["expired"]` 文案调整为「已淡忘沉睡」，新增 `EVENT_TYPE_LABELS["recalled"]` = 「忽然想起」、`Motivation.last_recalled_at` 与 `ExtractionOutcome.rejected_ungrounded`。
- `store.py`：SQLite 自动迁移补齐 `last_recalled_at` 列，新增不可变沉睡索引快照与容量保护参数 `protected_id`。
- `config.py` / `_manifest.json`：版本升级至 `1.1.0`，新增 `require_source_grounding` 与沉睡重燃相关配置项。

## [1.0.1] - 2026-12-28

### 安全与权限修复
- **严控跨会话可见性与定向操作**：新增 `scope.allow_cross_session_targeting`（默认 `false`）与 `scope.cross_session_target_stream_ids` 白名单。默认情况下 LLM 工具 `list_autonomous_motivations` 与 `manage_autonomous_motivation` 仅可见与可操作当前会话；即便显式开启跨会话定向，也**严禁**任何会话枚举、创建或修改其他用户的私聊。WebUI 管理员创建入口保持完整可见性。
- **Fail-closed 会话识别与全局修改校验**：`_resolve_stream_info` 未命中时不再回退为 `"group"`，改为返回 `"unknown"`；`tool_manage_motivation` 在创建及修改（`update`/`complete`/`pause`/`dismiss`/`resume`）全局兴趣动机时统一执行 `_check_global_mutation_allowed` 校验；`extractor.py` 在未知会话类型时拒绝提炼。
- **`/motivation` 命令仅限管理员（operator）**：在 `@Command("motivation", ...)` 声明 `permission="operator"`，并在处理函数入口新增 `_is_command_operator` 插件侧纵深防御校验（校验 `plugin.permission` 与 `command_permissions.<plugin>.motivation.allow_users`，拒绝 `relayed_by_plugin` 代投递消息）。
- **冷却与开关守卫加固**：`extractor.py` 在 `force=False` 路径下直接强制执行 `min_extract_interval_seconds` 冷却；`scheduler.py` 的 `trigger_motivation` 在 `manual=True` 与自动路径均校验 `proactive.enabled`。
- 同步将 `plugin.config_version` 升级至 `1.0.1` 并补充完整安全边界单元测试与宿主契约测试。

## [1.0.0] - 2026-12-27

### 主要功能
- 首个开源正式版本：支持双层作用域自主动机（会话局部 + 全局兴趣）与平衡模式私聊隐私边界（默认禁止私聊写入全局池，同时支持私聊通过 `target_stream` 显式定向到群聊）。
- 基于 SQLite (WAL) 与无锁不可变内存快照缓存的持久化存储，提供终态关闭排空、原子提炼事务、消息水位扣减、相似度去重强化、容量裁剪及按每条动机独立计算的自然衰减与过期归档。
- 新增按会话加锁的异步消息提炼与后台巡检调度器，支持补提炼、近 7 日全局兴趣归纳、免打扰时段与统一投递锁保护的主动唤醒评估。
- 接入 `maisaka.planner.before_request`（不修改既有前缀与原 Item，尾部追加独立稳定 `UserMessageItem`）与 `maisaka.replyer.before_request`（轻量自然内心提示）。
- 提供 LLM 工具 `list_autonomous_motivations`（附带隐私过滤后的 `available_streams`）与 `manage_autonomous_motivation`（支持 `target_stream` 跨会话定向与全局动机 `proactive_ready=true` 明确警告）。
- 提供严格会话隔离的 `/motivation`（`/动机`）聊天命令，支持序号或 ID 操作、`ignore` 忽略与简洁摘要展示。
- 提供声明式 WebUI v2 面板（「自主动机总览」「手动创建与维护」）、首页摘要卡片、精确 SQL 统计、中文日志标签、后台异步扫描/巡检任务及 `stream_id` 展示。
- 补充 `GPL-3.0-or-later` `LICENSE`、最小权限 Manifest v2 声明、完整中文 `README.md` 及分层测试套件（含宿主契约校验）。
