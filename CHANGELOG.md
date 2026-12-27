# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 风格记录变更。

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
