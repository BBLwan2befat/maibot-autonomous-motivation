"""自主动机插件主入口。

通过双层作用域（会话局部 + 全局兴趣）让麦麦从群聊与私聊中自主生成、
演化并消费动机，完整打通 Hook 注入、主动唤醒、LLM 自主管理工具、
聊天命令与声明式 WebUI v2 管理面板。
"""

from datetime import datetime
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union, cast

import asyncio
import time

from maibot_sdk import (
    API,
    Command,
    HomeCard,
    HookHandler,
    MaiBotPlugin,
    PluginConfigBase,
    Tool,
)
from maibot_sdk.types import HookMode, HookOrder, ToolParameterInfo, ToolParamType

from .config import AutonomousMotivationConfig
from .extractor import MotivationExtractor
from .models import (
    GLOBAL_STREAM_ID,
    GLOBAL_STREAM_NAME,
    KIND_LABELS,
    KINDS,
    STATUS_LABELS,
    Motivation,
    format_stream_display_name,
)
from .prompt_builder import (
    build_planner_motivation_block,
    build_replyer_motivation_hint,
    inject_motivation_into_planner_items,
)
from .scheduler import MotivationScheduler, parse_message_timestamp
from .store import MotivationStore

PLUGIN_ID = "github.bblwan2befat.autonomous-motivation"
_RECENT_RECALL_TTL_SECONDS = 600.0


def _extract_message_text(message: Dict[str, Any]) -> str:
    """从序列化 SessionMessage 中提取可读纯文本。"""
    for field in ("processed_plain_text", "display_message"):
        value = message.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _extract_latest_user_text_from_items(items: Sequence[Dict[str, Any]]) -> str:
    """纯内存倒序寻找最新一条非本插件注入的用户消息文本。"""
    for item in reversed(items):
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("item_type") or "")
        if item_type not in {"UserMessageItem", "MessageItem"}:
            continue
        meta = item.get("meta")
        if isinstance(meta, dict):
            item_id = str(meta.get("item_id") or "")
            if item_id.startswith("autonomous_motivation:"):
                continue
        parts = item.get("parts")
        if not isinstance(parts, list):
            continue
        texts: List[str] = []
        for part in parts:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str) and text.strip():
                    texts.append(text.strip())
        if texts:
            return "\n".join(texts)
    return ""


def _format_timestamp(ts: float) -> str:
    if ts <= 0:
        return "暂无"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


def _extract_stream_meta_from_message(message: Dict[str, Any]) -> Tuple[str, str, str, str]:
    """从序列化 SessionMessage 中解析 (stream_id, stream_name, chat_type, platform)。"""
    stream_id = str(message.get("session_id") or "").strip()
    platform = str(message.get("platform") or "").strip()
    message_info = message.get("message_info")
    if not isinstance(message_info, dict):
        message_info = {}
    group_info = message_info.get("group_info")
    user_info = message_info.get("user_info")
    group_id = str(group_info.get("group_id") or "").strip() if isinstance(group_info, dict) else ""
    group_name = str(group_info.get("group_name") or "").strip() if isinstance(group_info, dict) else ""
    user_nickname = str(user_info.get("user_nickname") or "").strip() if isinstance(user_info, dict) else ""
    user_cardname = str(user_info.get("user_cardname") or "").strip() if isinstance(user_info, dict) else ""
    chat_type = "group" if group_id else "private"
    stream_name = format_stream_display_name(
        stream_id=stream_id,
        chat_type=chat_type,
        group_name=group_name,
        user_nickname=user_nickname,
        user_cardname=user_cardname,
    )
    return stream_id, stream_name, chat_type, platform


def _parse_int_pct(value: Union[str, int], field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} 必须是 0 到 100 之间的整数")
    cleaned = str(value).strip().rstrip("%")
    try:
        numeric = int(cleaned)
    except ValueError as exc:
        raise ValueError(f"{field_name} 必须是 0 到 100 之间的整数") from exc
    if not 0 <= numeric <= 100:
        raise ValueError(f"{field_name} 必须在 0 到 100 之间")
    return numeric / 100.0


def _short_text(text: str, max_len: int = 60) -> str:
    cleaned = text.strip().replace("\n", " ")
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _normalize_scoped_user_ids(raw_entries: Any) -> set[str]:
    """将 platform:user_id 列表规范化为集合（仅平台前缀转小写，保留 user_id 大小写）。"""
    if not isinstance(raw_entries, (list, tuple, set)):
        return set()
    normalized: set[str] = set()
    for entry in raw_entries:
        if not isinstance(entry, str):
            continue
        text = entry.strip()
        if ":" not in text:
            continue
        platform_part, _, user_part = text.partition(":")
        platform_clean = platform_part.strip().lower()
        user_clean = user_part.strip()
        if platform_clean and user_clean:
            normalized.add(f"{platform_clean}:{user_clean}")
    return normalized


class AutonomousMotivationPlugin(MaiBotPlugin):
    """麦麦自主动机插件。"""

    config_model: ClassVar[type[PluginConfigBase] | None] = AutonomousMotivationConfig
    config_reload_subscriptions: ClassVar[tuple[str, ...]] = ("bot",)

    def __init__(self) -> None:
        super().__init__()
        self._store: Optional[MotivationStore] = None
        self._extractor: Optional[MotivationExtractor] = None
        self._scheduler: Optional[MotivationScheduler] = None
        self._stream_meta: Dict[str, Tuple[str, str]] = {}
        self._running_extractions: set[str] = set()
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._webui_job_task: Optional[asyncio.Task[None]] = None
        self._last_job_summary: str = "暂无后台扫描或巡检记录"
        self._recent_recalls: Dict[str, Dict[str, float]] = {}
        self._bot_name: str = "麦麦"
        self._bot_personality: str = ""

    def _cfg(self) -> AutonomousMotivationConfig:
        return cast(AutonomousMotivationConfig, self.config)

    def _require_store(self) -> MotivationStore:
        if self._store is None:
            raise RuntimeError("自主动机存储尚未初始化，请确认插件已完成 on_load()")
        return self._store

    def _require_extractor(self) -> MotivationExtractor:
        if self._extractor is None:
            raise RuntimeError("自主动机提炼器尚未初始化，请确认插件已完成 on_load()")
        return self._extractor

    def _require_scheduler(self) -> MotivationScheduler:
        if self._scheduler is None:
            raise RuntimeError("自主动机调度器尚未初始化，请确认插件已完成 on_load()")
        return self._scheduler

    def _get_persona(self) -> Tuple[str, str]:
        return self._bot_name, self._bot_personality

    def _is_stream_allowed(self, stream_id: str, chat_type: str = "") -> bool:
        if not stream_id:
            return False
        cfg = self._cfg()
        if chat_type == "group" and not cfg.scope.enable_group:
            return False
        if chat_type == "private" and not cfg.scope.enable_private:
            return False
        blocked = {item.strip() for item in cfg.scope.blocked_stream_ids if item.strip()}
        if stream_id in blocked:
            return False
        allowed = {item.strip() for item in cfg.scope.allowed_stream_ids if item.strip()}
        if allowed and stream_id not in allowed:
            return False
        return True

    async def _refresh_bot_persona(self, bot_config_data: Optional[Dict[str, Any]] = None) -> None:
        if isinstance(bot_config_data, dict):
            bot_section = bot_config_data.get("bot")
            if isinstance(bot_section, dict):
                nickname = str(bot_section.get("nickname") or "").strip()
                if nickname:
                    self._bot_name = nickname
            personality_section = bot_config_data.get("personality")
            if isinstance(personality_section, dict):
                personality = str(personality_section.get("personality") or "").strip()
                if personality:
                    self._bot_personality = personality
            return

        nickname = await self.ctx.config.get("bot.nickname", "麦麦")
        if isinstance(nickname, str) and nickname.strip():
            self._bot_name = nickname.strip()
        personality = await self.ctx.config.get("personality.personality", "")
        if isinstance(personality, str):
            self._bot_personality = personality.strip()

    async def _load_stream_meta_cache(self) -> None:
        store = self._require_store()
        activities = await store.async_list_session_activities(limit=200)
        for activity in activities:
            self._stream_meta[activity.stream_id] = (activity.stream_name, activity.chat_type)

    async def _resolve_stream_info(self, stream_id: str) -> Tuple[str, str]:
        if stream_id in self._stream_meta:
            return self._stream_meta[stream_id]
        streams = await self.ctx.chat.get_all_streams(platform="all_platforms")
        if isinstance(streams, list):
            for stream in streams:
                if not isinstance(stream, dict):
                    continue
                sid = str(stream.get("session_id") or stream.get("stream_id") or "").strip()
                if sid != stream_id:
                    continue
                chat_type = (
                    "group"
                    if stream.get("is_group_session") or stream.get("chat_type") == "group"
                    else "private"
                )
                name = format_stream_display_name(
                    stream_id=sid,
                    chat_type=chat_type,
                    group_name=str(stream.get("group_name") or ""),
                    user_nickname=str(stream.get("user_nickname") or ""),
                    user_cardname=str(stream.get("user_cardname") or ""),
                )
                self._stream_meta[sid] = (name, chat_type)
                return name, chat_type
        return "未知会话", "unknown"

    async def _get_caller_chat_type(self, stream_id: str) -> str:
        if not stream_id:
            return "unknown"
        if stream_id in self._stream_meta:
            return self._stream_meta[stream_id][1]
        _, chat_type = await self._resolve_stream_info(stream_id)
        return chat_type

    def _is_cross_session_target_allowed(
        self,
        sid: str,
        ctype: str,
        *,
        caller_stream_id: str,
        caller_chat_type: str,
    ) -> bool:
        """判定调用方会话是否允许可见或定向操作目标聊天流（fail-closed）。"""
        if not sid or sid == GLOBAL_STREAM_ID or not self._is_stream_allowed(sid, ctype):
            return False
        if not caller_stream_id or caller_chat_type not in {"group", "private"}:
            return False
        if sid == caller_stream_id:
            return ctype == caller_chat_type
        # 严禁任何会话跨会话枚举或操作其他用户的私聊。
        if ctype != "group":
            return False
        cfg = self._cfg()
        if not cfg.scope.allow_cross_session_targeting:
            return False
        whitelist = {item.strip() for item in cfg.scope.cross_session_target_stream_ids if item.strip()}
        if whitelist and sid not in whitelist:
            return False
        return True

    def _check_global_mutation_allowed(self, stream_id: str, caller_chat_type: str) -> Optional[str]:
        """校验调用方是否允许创建或修改全局兴趣动机；不允许时返回拒绝原因。"""
        cfg = self._cfg()
        if not cfg.scope.enable_global:
            return "全局兴趣池当前未启用"
        if not stream_id or caller_chat_type not in {"group", "private"}:
            return "无法确认当前会话来源，出于安全保护禁止写入或修改全局兴趣池。"
        if not self._is_stream_allowed(stream_id, caller_chat_type):
            return "当前聊天流已被禁用或不在白名单中，禁止操作全局兴趣池。"
        if caller_chat_type == "private" and not cfg.scope.allow_private_to_global:
            return "出于隐私保护，当前未开启 allow_private_to_global，禁止从私聊直接写入或修改全局兴趣池。"
        return None

    async def _list_available_streams(
        self,
        *,
        caller_stream_id: str = "",
        caller_chat_type: str = "",
        allow_all_for_admin: bool = False,
    ) -> List[Dict[str, Any]]:
        """列出当前调用方允许访问的真实聊天流；非管理员路径默认仅允许当前会话且严禁暴露其他私聊。"""
        merged: Dict[str, Dict[str, Any]] = {}

        def _upsert(sid: str, sname: str, ctype: str, platform: str) -> None:
            if not sid or sid == GLOBAL_STREAM_ID:
                return
            if not self._is_stream_allowed(sid, ctype):
                return
            self._stream_meta[sid] = (sname, ctype)
            if not allow_all_for_admin and not self._is_cross_session_target_allowed(
                sid,
                ctype,
                caller_stream_id=caller_stream_id,
                caller_chat_type=caller_chat_type,
            ):
                return
            existing = merged.get(sid)
            if existing is None:
                merged[sid] = {
                    "stream_id": sid,
                    "stream_name": sname,
                    "chat_type": ctype,
                    "platform": platform,
                    "is_current": bool(caller_stream_id and sid == caller_stream_id),
                }
            elif not existing["platform"] and platform:
                existing["platform"] = platform

        streams = await self.ctx.chat.get_all_streams(platform="all_platforms")
        if isinstance(streams, list):
            for stream in streams:
                if not isinstance(stream, dict):
                    continue
                sid = str(stream.get("session_id") or stream.get("stream_id") or "").strip()
                ctype = (
                    "group"
                    if stream.get("is_group_session") or stream.get("chat_type") == "group"
                    else "private"
                )
                sname = format_stream_display_name(
                    stream_id=sid,
                    chat_type=ctype,
                    group_name=str(stream.get("group_name") or ""),
                    user_nickname=str(stream.get("user_nickname") or ""),
                    user_cardname=str(stream.get("user_cardname") or ""),
                )
                _upsert(sid, sname, ctype, str(stream.get("platform") or "").strip())

        activities = await self._require_store().async_list_session_activities(limit=200)
        for activity in activities:
            _upsert(activity.stream_id, activity.stream_name, activity.chat_type, activity.platform)

        result = list(merged.values())
        result.sort(
            key=lambda item: (
                0 if item["is_current"] else 1,
                0 if item["chat_type"] == "group" else 1,
                item["stream_name"].lower(),
            )
        )
        return result

    async def _resolve_target_stream(
        self,
        target_stream: str,
        *,
        caller_stream_id: str = "",
        caller_chat_type: str = "",
        allow_all_for_admin: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """按 stream_id 精确匹配 -> 名称精确匹配 -> 名称子串匹配解析目标聊天流。"""
        query = target_stream.strip()
        if not query:
            return None, []
        query_lower = query.lower()
        streams = await self._list_available_streams(
            caller_stream_id=caller_stream_id,
            caller_chat_type=caller_chat_type,
            allow_all_for_admin=allow_all_for_admin,
        )

        exact_id = [item for item in streams if item["stream_id"].lower() == query_lower]
        if exact_id:
            return exact_id[0], []

        exact_name = [item for item in streams if item["stream_name"].lower() == query_lower]
        if len(exact_name) == 1:
            return exact_name[0], []
        if len(exact_name) > 1:
            return None, exact_name

        partial = [item for item in streams if query_lower in item["stream_name"].lower()]
        if len(partial) == 1:
            return partial[0], []
        if len(partial) > 1:
            return None, partial
        return None, []

    async def _seed_target_activity(
        self,
        *,
        stream_id: str,
        stream_name: str,
        chat_type: str,
        platform: str = "",
    ) -> None:
        """为跨会话指定的目标聊天流补齐最近消息时间戳，便于主动唤醒判断静默时长。"""
        recent = await self.ctx.message.get_recent(chat_id=stream_id, limit=1)
        latest_ts = (
            max((parse_message_timestamp(msg) for msg in recent), default=0.0)
            if isinstance(recent, list)
            else 0.0
        )
        await self._require_store().async_seed_session_activity(
            stream_id=stream_id,
            stream_name=stream_name,
            chat_type=chat_type,
            platform=platform,
            last_message_at=latest_ts,
        )

    def _mark_recent_recall(self, stream_id: str, motivation_id: str, now: float) -> None:
        bucket = self._recent_recalls.setdefault(stream_id, {})
        bucket[motivation_id] = now

    def _get_recent_recall_ids(self, stream_id: str, now: float) -> set[str]:
        bucket = self._recent_recalls.get(stream_id)
        if not bucket:
            return set()
        cutoff = now - _RECENT_RECALL_TTL_SECONDS
        expired_keys = [mid for mid, ts in bucket.items() if ts < cutoff]
        for mid in expired_keys:
            bucket.pop(mid, None)
        if not bucket:
            self._recent_recalls.pop(stream_id, None)
            return set()
        return set(bucket.keys())

    def _spawn_background_recall(
        self,
        *,
        stream_id: str,
        motivation: Motivation,
        matched_terms: List[str],
        now: float,
    ) -> None:
        cfg = self._cfg()
        store = self._store
        if store is None:
            return
        max_active = (
            cfg.scope.max_active_global
            if motivation.scope == "global"
            else cfg.scope.max_active_per_session
        )

        async def _runner() -> None:
            try:
                recalled = await store.async_recall_motivation(
                    motivation.id,
                    revive_intensity=cfg.lifecycle.recall_revive_intensity,
                    recall_ttl_hours=cfg.lifecycle.recall_ttl_hours,
                    matched_terms=matched_terms,
                    max_active=max_active,
                    now=now,
                )
                if recalled is not None:
                    self.ctx.logger.info(
                        f"[autonomous_motivation] 忽然想起沉睡动机 ({stream_id}): "
                        f"{recalled.title} (命中={','.join(matched_terms)})"
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.ctx.logger.warning(f"[autonomous_motivation] 沉睡动机重燃落库失败 ({motivation.id}): {exc}")

        task = asyncio.create_task(_runner(), name=f"motivation_recall_{motivation.id[:8]}")
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _spawn_background_extraction(self, stream_id: str, stream_name: str, chat_type: str) -> None:
        if stream_id in self._running_extractions:
            return
        self._running_extractions.add(stream_id)
        task = asyncio.create_task(
            self._run_extraction_task(stream_id=stream_id, stream_name=stream_name, chat_type=chat_type),
            name=f"motivation_extract_{stream_id[:8]}",
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _run_extraction_task(self, *, stream_id: str, stream_name: str, chat_type: str) -> None:
        try:
            outcome = await self._require_extractor().extract_for_session(
                stream_id=stream_id,
                stream_name=stream_name,
                chat_type=chat_type,
                force=False,
            )
            if outcome.created or outcome.reinforced or outcome.completed or outcome.global_created:
                self.ctx.logger.info(
                    f"[autonomous_motivation] 提炼完成 ({stream_name}): "
                    f"新增={len(outcome.created)} 强化={len(outcome.reinforced)} "
                    f"完结={len(outcome.completed)} 全局={len(outcome.global_created)}"
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.ctx.logger.error(f"[autonomous_motivation] 异步提炼失败 ({stream_name}): {exc}", exc_info=True)
        finally:
            self._running_extractions.discard(stream_id)

    def _submit_webui_job(self, label: str, coro_factory: Any) -> Dict[str, Any]:
        """将耗时 WebUI 扫描/巡检操作提交为后台单实例任务，避免触发宿主 10s RPC 超时。"""
        if self._webui_job_task is not None and not self._webui_job_task.done():
            return {"started": False, "status": "已有后台扫描或巡检任务正在运行，请稍后刷新查看结果"}

        self._last_job_summary = f"{label}进行中（开始于 {_format_timestamp(time.time())}）…"

        async def _runner() -> None:
            try:
                summary = await coro_factory()
                self._last_job_summary = f"{label}完成（{_format_timestamp(time.time())}）：{summary}"
            except asyncio.CancelledError:
                self._last_job_summary = f"{label}已取消（{_format_timestamp(time.time())}）"
                raise
            except Exception as exc:
                self._last_job_summary = f"{label}失败（{_format_timestamp(time.time())}）：{exc}"
                self.ctx.logger.error(f"[autonomous_motivation] WebUI {label}失败: {exc}", exc_info=True)

        task = asyncio.create_task(_runner(), name="autonomous_motivation_webui_job")
        self._webui_job_task = task
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return {"started": True, "status": f"已提交「{label}」后台任务，稍后刷新即可查看结果"}

    # ===== 生命周期 =====

    async def on_load(self) -> None:
        db_path = self.ctx.paths.data_dir / "motivations.db"
        self._store = MotivationStore(db_path)
        await self._store.async_init()
        await self._load_stream_meta_cache()
        await self._refresh_bot_persona()

        self._extractor = MotivationExtractor(
            ctx=self.ctx,
            store=self._store,
            get_config=self._cfg,
            get_persona=self._get_persona,
            is_stream_allowed=self._is_stream_allowed,
        )
        self._scheduler = MotivationScheduler(
            ctx=self.ctx,
            store=self._store,
            extractor=self._extractor,
            get_config=self._cfg,
            is_stream_allowed=self._is_stream_allowed,
        )
        await self._scheduler.reconcile(self._cfg().plugin.enabled)
        self.ctx.logger.info(f"[autonomous_motivation] 已加载，数据库：{db_path}")

    async def on_unload(self) -> None:
        if self._scheduler is not None:
            await self._scheduler.stop()
        pending = list(self._background_tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._background_tasks.clear()
        self._running_extractions.clear()
        self._recent_recalls.clear()
        self._webui_job_task = None
        if self._store is not None:
            await self._store.async_close()
        self.ctx.logger.info("[autonomous_motivation] 已卸载")

    async def on_config_update(self, scope: str, config_data: Dict[str, Any], version: str) -> None:
        del version
        if scope == "bot":
            await self._refresh_bot_persona(config_data)
            return
        if scope == "self" and self._scheduler is not None:
            await self._scheduler.reconcile(self._cfg().plugin.enabled)

    # ===== Hook 订阅 =====

    @HookHandler(
        "chat.receive.after_process",
        name="observe_incoming_message",
        description="记录会话活跃度并在累计新消息达到阈值时异步提炼自主动机",
        mode=HookMode.OBSERVE,
        order=HookOrder.LATE,
        timeout_ms=3000,
    )
    async def observe_incoming_message(self, message: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
        del kwargs
        cfg = self._cfg()
        if not cfg.plugin.enabled or not isinstance(message, dict) or self._store is None:
            return {"action": "continue"}
        if message.get("is_command") or message.get("is_notify"):
            return {"action": "continue"}

        stream_id, stream_name, chat_type, platform = _extract_stream_meta_from_message(message)
        if not stream_id:
            return {"action": "continue"}
        self._stream_meta[stream_id] = (stream_name, chat_type)

        if not self._is_stream_allowed(stream_id, chat_type):
            return {"action": "continue"}

        msg_ts = parse_message_timestamp(message) or time.time()
        activity = await self._store.async_record_incoming_message(
            stream_id=stream_id,
            stream_name=stream_name,
            chat_type=chat_type,
            platform=platform,
            now=msg_ts,
        )
        now = time.time()
        if cfg.lifecycle.enable_dormant_recall:
            msg_text = _extract_message_text(message)
            if msg_text:
                recall_hits = self._store.find_cached_dormant_recall_for_session(
                    stream_id,
                    msg_text,
                    include_global=cfg.scope.enable_global,
                    retention_days=cfg.lifecycle.dormant_retention_days,
                    cooldown_hours=cfg.lifecycle.recall_cooldown_hours,
                    max_items=1,
                    now=now,
                )
                if recall_hits:
                    hit_item, _, matched_terms = recall_hits[0]
                    max_active = (
                        cfg.scope.max_active_global
                        if hit_item.scope == "global"
                        else cfg.scope.max_active_per_session
                    )
                    recalled = await self._store.async_recall_motivation(
                        hit_item.id,
                        revive_intensity=cfg.lifecycle.recall_revive_intensity,
                        recall_ttl_hours=cfg.lifecycle.recall_ttl_hours,
                        matched_terms=matched_terms,
                        max_active=max_active,
                        now=now,
                    )
                    if recalled is not None:
                        self._mark_recent_recall(stream_id, recalled.id, now)
                        self.ctx.logger.info(
                            f"[autonomous_motivation] 忽然想起沉睡动机 ({stream_name}): "
                            f"{recalled.title} (命中={','.join(matched_terms)})"
                        )

        if (
            activity.pending_message_count >= cfg.extraction.message_threshold
            and (now - activity.last_extracted_at) >= cfg.extraction.min_extract_interval_seconds
        ):
            self._spawn_background_extraction(stream_id, stream_name, chat_type)
        return {"action": "continue"}

    @HookHandler(
        "send_service.after_send",
        name="observe_bot_send",
        description="记录麦麦最近发言时间，用于主动唤醒前的静默窗口判断",
        mode=HookMode.OBSERVE,
        order=HookOrder.LATE,
        timeout_ms=2000,
    )
    async def observe_bot_send(
        self,
        message: Optional[Dict[str, Any]] = None,
        sent: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if not sent or not isinstance(message, dict) or self._store is None:
            return {"action": "continue"}
        stream_id, stream_name, chat_type, platform = _extract_stream_meta_from_message(message)
        if not stream_id:
            return {"action": "continue"}
        self._stream_meta[stream_id] = (stream_name, chat_type)
        await self._store.async_record_bot_send(
            stream_id=stream_id,
            stream_name=stream_name,
            chat_type=chat_type,
            platform=platform,
        )
        return {"action": "continue"}

    @HookHandler(
        "maisaka.planner.before_request",
        name="inject_motivations_to_planner",
        description="在 Planner 请求尾部追加独立动机上下文（不修改既有前缀与原 Item）",
        mode=HookMode.BLOCKING,
        order=HookOrder.NORMAL,
        timeout_ms=2500,
    )
    async def inject_motivations_to_planner(
        self,
        items: Optional[List[Dict[str, Any]]] = None,
        session_id: str = "",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        cfg = self._cfg()
        if (
            not cfg.plugin.enabled
            or not cfg.injection.inject_planner
            or not isinstance(items, list)
            or not session_id
            or self._store is None
        ):
            return {"action": "continue"}

        stream_name, chat_type = self._stream_meta.get(session_id, ("", ""))
        if not self._is_stream_allowed(session_id, chat_type):
            return {"action": "continue"}

        now = time.time()
        session_items, global_items = self._store.get_cached_active_for_session(
            session_id,
            min_intensity=cfg.injection.min_inject_intensity,
            max_session=cfg.injection.max_session_items,
            max_global=cfg.injection.max_global_items,
            include_global=cfg.scope.enable_global,
        )
        recent_recall_ids = self._get_recent_recall_ids(session_id, now)
        recalled_items: List[Motivation] = [
            item for item in (*session_items, *global_items) if item.id in recent_recall_ids
        ]
        if cfg.lifecycle.enable_dormant_recall and not recalled_items:
            latest_text = _extract_latest_user_text_from_items(items)
            if latest_text:
                recall_hits = self._store.find_cached_dormant_recall_for_session(
                    session_id,
                    latest_text,
                    include_global=cfg.scope.enable_global,
                    retention_days=cfg.lifecycle.dormant_retention_days,
                    cooldown_hours=cfg.lifecycle.recall_cooldown_hours,
                    max_items=1,
                    now=now,
                )
                if recall_hits:
                    hit_item, _, matched_terms = recall_hits[0]
                    recalled_items.append(hit_item)
                    self._mark_recent_recall(session_id, hit_item.id, now)
                    self._spawn_background_recall(
                        stream_id=session_id,
                        motivation=hit_item,
                        matched_terms=matched_terms,
                        now=now,
                    )

        block = build_planner_motivation_block(
            session_items,
            global_items,
            recalled_motivations=recalled_items,
            stream_name=stream_name,
        )
        if not block:
            return {"action": "continue"}

        injected_items = inject_motivation_into_planner_items(items, block)
        return {
            "action": "continue",
            "modified_kwargs": {**kwargs, "items": injected_items, "session_id": session_id},
        }

    @HookHandler(
        "maisaka.replyer.before_request",
        name="inject_motivations_to_replyer",
        description="向 Replyer extra_prompt 追加简洁自然的内心动机提示",
        mode=HookMode.BLOCKING,
        order=HookOrder.NORMAL,
        timeout_ms=2000,
    )
    async def inject_motivations_to_replyer(
        self,
        session_id: str = "",
        extra_prompt: str = "",
        match_text: str = "",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        cfg = self._cfg()
        if (
            not cfg.plugin.enabled
            or not cfg.injection.inject_replyer
            or not session_id
            or self._store is None
        ):
            return {"action": "continue"}

        _, chat_type = self._stream_meta.get(session_id, ("", ""))
        if not self._is_stream_allowed(session_id, chat_type):
            return {"action": "continue"}

        now = time.time()
        session_items, global_items = self._store.get_cached_active_for_session(
            session_id,
            min_intensity=cfg.injection.min_inject_intensity,
            max_session=min(cfg.injection.max_session_items, 2),
            max_global=min(cfg.injection.max_global_items, 2),
            include_global=cfg.scope.enable_global,
        )
        recent_recall_ids = self._get_recent_recall_ids(session_id, now)
        recalled_items: List[Motivation] = [
            item for item in (*session_items, *global_items) if item.id in recent_recall_ids
        ]
        if cfg.lifecycle.enable_dormant_recall and not recalled_items and match_text.strip():
            recall_hits = self._store.find_cached_dormant_recall_for_session(
                session_id,
                match_text,
                include_global=cfg.scope.enable_global,
                retention_days=cfg.lifecycle.dormant_retention_days,
                cooldown_hours=cfg.lifecycle.recall_cooldown_hours,
                max_items=1,
                now=now,
            )
            if recall_hits:
                recalled_items.append(recall_hits[0][0])

        hint = build_replyer_motivation_hint(
            session_items,
            global_items,
            recalled_motivations=recalled_items,
        )
        if not hint:
            return {"action": "continue"}

        merged = f"{extra_prompt}\n{hint}" if extra_prompt.strip() else hint
        return {
            "action": "continue",
            "modified_kwargs": {**kwargs, "session_id": session_id, "extra_prompt": merged},
        }

    # ===== LLM 工具 =====

    @Tool(
        "list_autonomous_motivations",
        description=(
            "查看自己当前在当前聊天流中的局部自主动机、跨会话的全局兴趣动机，"
            "以及当前允许访问的聊天流列表（available_streams；默认仅包含当前会话，"
            "仅在管理员开启 allow_cross_session_targeting 后才包含白名单内的其他群聊，"
            "且绝不会暴露其他用户的私聊）。"
        ),
        parameters=[
            ToolParameterInfo(
                name="include_paused",
                param_type=ToolParamType.BOOLEAN,
                description="是否同时包含已暂停的动机",
                required=False,
            ),
            ToolParameterInfo(
                name="include_streams",
                param_type=ToolParamType.BOOLEAN,
                description="是否同时返回当前允许访问的聊天流列表（默认 true）",
                required=False,
            ),
        ],
    )
    async def tool_list_motivations(
        self,
        stream_id: str = "",
        include_paused: bool = False,
        include_streams: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        caller_chat_type = await self._get_caller_chat_type(stream_id)
        if not stream_id or caller_chat_type not in {"group", "private"} or not self._is_stream_allowed(
            stream_id, caller_chat_type
        ):
            empty_result: Dict[str, Any] = {
                "session_motivations": [],
                "global_motivations": [],
            }
            if include_streams:
                empty_result["available_streams"] = []
            return empty_result

        store = self._require_store()
        statuses = ("active", "paused") if include_paused else ("active",)
        session_list = await store.async_list_motivations(
            scope="session",
            stream_id=stream_id,
            statuses=statuses,
            limit=15,
        )
        global_list = (
            await store.async_list_motivations(scope="global", statuses=statuses, limit=15)
            if self._cfg().scope.enable_global
            else []
        )
        result: Dict[str, Any] = {
            "session_motivations": [item.to_dict() for item in session_list],
            "global_motivations": [item.to_dict() for item in global_list],
        }
        if include_streams:
            streams = await self._list_available_streams(
                caller_stream_id=stream_id,
                caller_chat_type=caller_chat_type,
            )
            result["available_streams"] = [
                {
                    "stream_id": item["stream_id"],
                    "stream_name": item["stream_name"],
                    "chat_type": item["chat_type"],
                    "is_current": item["is_current"],
                }
                for item in streams[:30]
            ]
        return result

    @Tool(
        "manage_autonomous_motivation",
        description=(
            "自主管理自己的内心动机：支持创建新动机(create)、更新强度或内容(update)、"
            "标记完成(complete)、暂停(pause)、恢复(resume)或忽略(dismiss)。"
            "跨会话 target_stream 默认关闭，仅在管理员显式开启 allow_cross_session_targeting 时允许"
            "定向到白名单内的其他群聊；绝不允许跨会话暴露或操作其他用户的私聊。"
        ),
        parameters=[
            ToolParameterInfo(
                name="action",
                param_type=ToolParamType.STRING,
                description="操作类型：create / update / complete / pause / resume / dismiss",
                required=True,
            ),
            ToolParameterInfo(
                name="motivation_id",
                param_type=ToolParamType.STRING,
                description="目标动机 ID（create 时不需要）",
                required=False,
            ),
            ToolParameterInfo(
                name="scope",
                param_type=ToolParamType.STRING,
                description=(
                    "作用域：session（绑定具体聊天流，支持 proactive_ready 主动唤醒，默认）"
                    "或 global（跨会话背景兴趣，不支持主动唤醒）"
                ),
                required=False,
            ),
            ToolParameterInfo(
                name="target_stream",
                param_type=ToolParamType.STRING,
                description="可选：目标群聊/私聊名称关键词或 stream_id（留空表示当前会话；填入后可跨会话创建或操作局部动机）",
                required=False,
            ),
            ToolParameterInfo(
                name="title",
                param_type=ToolParamType.STRING,
                description="动机简短标题（create 必填）",
                required=False,
            ),
            ToolParameterInfo(
                name="content",
                param_type=ToolParamType.STRING,
                description="动机具体内心想法（create 必填）",
                required=False,
            ),
            ToolParameterInfo(
                name="kind",
                param_type=ToolParamType.STRING,
                description="类型：curiosity / social_followup / topic_share / personal_goal / playful_impulse",
                required=False,
            ),
            ToolParameterInfo(
                name="trigger_hint",
                param_type=ToolParamType.STRING,
                description="什么时候适合提或做",
                required=False,
            ),
            ToolParameterInfo(
                name="intensity",
                param_type=ToolParamType.FLOAT,
                description="动机强度（0.0~1.0）",
                required=False,
            ),
            ToolParameterInfo(
                name="urgency",
                param_type=ToolParamType.FLOAT,
                description="紧迫度（0.0~1.0）",
                required=False,
            ),
            ToolParameterInfo(
                name="proactive_ready",
                param_type=ToolParamType.BOOLEAN,
                description="是否适合在目标群/私聊安静后主动开口（仅 scope='session' 生效）",
                required=False,
            ),
            ToolParameterInfo(
                name="note",
                param_type=ToolParamType.STRING,
                description="操作备注说明",
                required=False,
            ),
        ],
    )
    async def tool_manage_motivation(
        self,
        action: str,
        stream_id: str = "",
        motivation_id: str = "",
        scope: str = "session",
        target_stream: str = "",
        title: str = "",
        content: str = "",
        kind: str = "curiosity",
        trigger_hint: str = "",
        intensity: Optional[float] = None,
        urgency: Optional[float] = None,
        proactive_ready: Optional[bool] = None,
        note: str = "",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        store = self._require_store()
        cfg = self._cfg()
        normalized_action = action.strip().lower()
        target_query = target_stream.strip()
        caller_chat_type = await self._get_caller_chat_type(stream_id)

        if normalized_action == "create":
            requested_scope = "global" if scope.strip().lower() == "global" else "session"
            response_extra: Dict[str, Any] = {}

            if target_query:
                matched, candidates = await self._resolve_target_stream(
                    target_query,
                    caller_stream_id=stream_id,
                    caller_chat_type=caller_chat_type,
                )
                if candidates:
                    return {
                        "success": False,
                        "error": f"目标会话「{target_query}」匹配到多个聊天流，请提供更精确的名称或 stream_id",
                        "candidates": [
                            {"stream_id": item["stream_id"], "stream_name": item["stream_name"]}
                            for item in candidates[:10]
                        ],
                    }
                if matched is None:
                    available = await self._list_available_streams(
                        caller_stream_id=stream_id,
                        caller_chat_type=caller_chat_type,
                    )
                    error_msg = f"未找到匹配「{target_query}」且当前可访问的真实聊天流"
                    if not cfg.scope.allow_cross_session_targeting:
                        error_msg += "（当前未开启跨会话定向 allow_cross_session_targeting，仅允许操作当前会话）"
                    return {
                        "success": False,
                        "error": error_msg,
                        "available_streams": [
                            {"stream_id": item["stream_id"], "stream_name": item["stream_name"]}
                            for item in available[:20]
                        ],
                    }
                target_sid = matched["stream_id"]
                target_name = matched["stream_name"]
                target_chat_type = matched["chat_type"]
                target_platform = matched["platform"]
                if requested_scope == "global":
                    response_extra["note"] = (
                        f"已指定 target_stream=「{target_name}」，已自动绑定为该会话的局部动机（scope='session'）以支持主动唤醒。"
                    )
                await self._seed_target_activity(
                    stream_id=target_sid,
                    stream_name=target_name,
                    chat_type=target_chat_type,
                    platform=target_platform,
                )
                created = await store.async_create(
                    scope="session",
                    stream_id=target_sid,
                    stream_name=target_name,
                    chat_type=target_chat_type,
                    title=title,
                    content=content,
                    kind=kind if kind in KINDS else "curiosity",
                    trigger_hint=trigger_hint,
                    intensity=0.6 if intensity is None else intensity,
                    urgency=0.35 if urgency is None else urgency,
                    proactive_ready=bool(proactive_ready) if proactive_ready is not None else False,
                    ttl_hours=cfg.lifecycle.default_ttl_hours,
                    actor="bot",
                    max_active=cfg.scope.max_active_per_session,
                )
                response_extra["target_stream_name"] = target_name
            elif requested_scope == "session":
                if not stream_id:
                    return {"success": False, "error": "创建会话局部动机需要有效的 stream_id 或 target_stream"}
                stream_name, chat_type = await self._resolve_stream_info(stream_id)
                if chat_type not in {"group", "private"}:
                    return {"success": False, "error": "无法识别当前聊天流类型，禁止创建局部动机"}
                if not self._is_stream_allowed(stream_id, chat_type):
                    return {"success": False, "error": "当前聊天流已被禁用或不在白名单中"}
                created = await store.async_create(
                    scope="session",
                    stream_id=stream_id,
                    stream_name=stream_name,
                    chat_type=chat_type,
                    title=title,
                    content=content,
                    kind=kind if kind in KINDS else "curiosity",
                    trigger_hint=trigger_hint,
                    intensity=0.6 if intensity is None else intensity,
                    urgency=0.35 if urgency is None else urgency,
                    proactive_ready=bool(proactive_ready) if proactive_ready is not None else False,
                    ttl_hours=cfg.lifecycle.default_ttl_hours,
                    actor="bot",
                    max_active=cfg.scope.max_active_per_session,
                )
            else:
                denied_reason = self._check_global_mutation_allowed(stream_id, caller_chat_type)
                if denied_reason:
                    return {"success": False, "error": denied_reason}
                created = await store.async_create(
                    scope="global",
                    stream_id=GLOBAL_STREAM_ID,
                    stream_name=GLOBAL_STREAM_NAME,
                    chat_type="global",
                    title=title,
                    content=content,
                    kind=kind if kind in KINDS else "personal_goal",
                    trigger_hint=trigger_hint,
                    intensity=0.55 if intensity is None else intensity,
                    urgency=0.15 if urgency is None else urgency,
                    proactive_ready=False,
                    ttl_hours=cfg.lifecycle.global_ttl_hours,
                    actor="bot",
                    max_active=cfg.scope.max_active_global,
                )
                if proactive_ready is True:
                    response_extra["warning"] = (
                        "全局动机不绑定具体聊天流，proactive_ready 已保持为 false；"
                        "若希望在当前聊天流安静后主动开口，请改用 scope='session'。"
                    )
            return {"success": True, "motivation": created.to_dict(), **response_extra}

        mid = motivation_id.strip()
        if not mid:
            return {"success": False, "error": f"操作 {normalized_action} 需要提供 motivation_id"}

        existing = await store.async_get_motivation(mid)
        if existing is None:
            return {"success": False, "error": f"未找到动机: {mid}"}
        if existing.scope == "global":
            denied_reason = self._check_global_mutation_allowed(stream_id, caller_chat_type)
            if denied_reason:
                return {"success": False, "error": denied_reason}
        elif existing.scope == "session":
            if not stream_id or caller_chat_type not in {"group", "private"}:
                return {"success": False, "error": "无法确认当前会话来源，禁止修改会话局部动机"}
            if existing.stream_id == stream_id:
                if not self._is_stream_allowed(existing.stream_id, existing.chat_type):
                    return {"success": False, "error": "当前聊天流已被禁用或不在白名单中"}
            else:
                if existing.chat_type == "private":
                    return {"success": False, "error": "出于隐私保护，禁止跨会话操作其他私聊的局部动机"}
                if not cfg.scope.allow_cross_session_targeting:
                    return {
                        "success": False,
                        "error": "当前未开启跨会话定向（allow_cross_session_targeting=false），不能跨会话修改其他聊天流的局部动机",
                    }
                if not target_query:
                    return {"success": False, "error": "不能跨会话修改其他聊天流的局部动机，如需跨会话操作请传入 target_stream"}
                matched, candidates = await self._resolve_target_stream(
                    target_query,
                    caller_stream_id=stream_id,
                    caller_chat_type=caller_chat_type,
                )
                if candidates or matched is None or matched["stream_id"] != existing.stream_id:
                    return {"success": False, "error": f"target_stream「{target_query}」与该动机所属会话不匹配或未在允许范围内"}

        if normalized_action == "update":
            updated = await store.async_update(
                mid,
                title=title or None,
                content=content or None,
                kind=kind if kind in KINDS else None,
                trigger_hint=trigger_hint if trigger_hint else None,
                intensity=intensity,
                urgency=urgency,
                proactive_ready=proactive_ready,
                note=note,
                actor="bot",
            )
            return {"success": updated is not None, "motivation": updated.to_dict() if updated else None}

        if normalized_action in {"complete", "pause", "dismiss"}:
            status_map = {"complete": "completed", "pause": "paused", "dismiss": "dismissed"}
            updated = await store.async_set_status(
                mid,
                status_map[normalized_action],
                actor="bot",
                note=note,
                max_active=cfg.scope.max_active_global if existing.scope == "global" else cfg.scope.max_active_per_session,
            )
            return {"success": updated is not None, "motivation": updated.to_dict() if updated else None}

        if normalized_action == "resume":
            updated = await store.async_set_status(
                mid,
                "active",
                actor="bot",
                note=note,
                max_active=cfg.scope.max_active_global if existing.scope == "global" else cfg.scope.max_active_per_session,
            )
            return {"success": updated is not None, "motivation": updated.to_dict() if updated else None}

        return {"success": False, "error": f"不支持的操作类型: {normalized_action}"}

    # ===== 聊天命令（严格会话隔离 + 支持列表序号） =====

    async def _resolve_command_target(
        self,
        token: str,
        *,
        stream_id: str,
        allow_global: bool,
    ) -> Optional[Motivation]:
        """仅在当前会话（及可选全局）范围内解析序号或 ID，杜绝跨会话越权与标题泄露。"""
        cleaned = token.strip()
        if not cleaned:
            return None
        store = self._require_store()
        session_items = await store.async_list_motivations(
            scope="session",
            stream_id=stream_id,
            statuses=("active", "paused"),
            limit=20,
        )
        if cleaned.isdigit():
            index = int(cleaned) - 1
            if 0 <= index < len(session_items):
                return session_items[index]
            return None

        candidate = await store.async_get_motivation(cleaned)
        if candidate is None:
            return None
        if candidate.scope == "session" and candidate.stream_id == stream_id:
            return candidate
        if allow_global and candidate.scope == "global" and self._cfg().scope.enable_global:
            return candidate
        return None

    async def _is_command_operator(
        self,
        *,
        platform: str = "",
        user_id: str = "",
        is_local_operator: bool = False,
        message: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """插件侧纵深防御校验 /motivation 命令调用者是否为 operator（拒绝插件代投递消息）。"""
        msg_dict = message if isinstance(message, dict) else {}
        message_info = msg_dict.get("message_info")
        if isinstance(message_info, dict):
            additional_config = message_info.get("additional_config")
            if isinstance(additional_config, dict) and additional_config.get("relayed_by_plugin"):
                return False
        if is_local_operator is True:
            return True

        resolved_platform = platform.strip() or str(msg_dict.get("platform") or "").strip()
        resolved_user_id = user_id.strip()
        if not resolved_user_id and isinstance(message_info, dict):
            user_info = message_info.get("user_info")
            if isinstance(user_info, dict):
                resolved_user_id = str(user_info.get("user_id") or "").strip()
        if not resolved_platform or not resolved_user_id:
            return False

        scoped_caller = f"{resolved_platform.lower()}:{resolved_user_id}"
        operator_list = await self.ctx.config.get("plugin.permission", [])
        if scoped_caller in _normalize_scoped_user_ids(operator_list):
            return True

        command_permissions = await self.ctx.config.get("plugin.command_permissions", {})
        if isinstance(command_permissions, dict):
            rule = command_permissions.get(f"{PLUGIN_ID}.motivation")
            allow_users: Any = None
            if isinstance(rule, dict):
                allow_users = rule.get("allow_users")
            elif rule is not None and hasattr(rule, "allow_users"):
                allow_users = rule.allow_users
            if scoped_caller in _normalize_scoped_user_ids(allow_users):
                return True
        return False

    @Command(
        "motivation",
        description="查看或管理麦麦的自主动机（仅限管理员 operator：list/generate/trigger/done/pause/resume/ignore/help）",
        pattern=r"^/(?:motivation|动机)(?:\s+(?P<subcmd>.*))?$",
        aliases=["动机"],
        permission="operator",
    )
    async def handle_motivation_command(
        self,
        stream_id: str = "",
        platform: str = "",
        user_id: str = "",
        is_local_operator: bool = False,
        message: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Tuple[bool, str, bool]:
        if not stream_id:
            return False, "缺少会话 ID", True

        if not await self._is_command_operator(
            platform=platform,
            user_id=user_id,
            is_local_operator=is_local_operator,
            message=message,
        ):
            denied = "你没有权限使用 /motivation 管理命令（仅限管理员 operator）。"
            await self.ctx.send.text(denied, stream_id)
            return False, denied, True

        matched_groups = kwargs.get("matched_groups")
        raw_subcmd = str(matched_groups.get("subcmd") or "").strip() if isinstance(matched_groups, dict) else ""
        parts = raw_subcmd.split()
        subcmd = parts[0].lower() if parts else "list"
        arg = parts[1].strip() if len(parts) > 1 else ""

        store = self._require_store()
        cfg = self._cfg()

        if subcmd in {"help", "帮助"}:
            help_text = (
                "自主动机命令（ID 也可直接填 list 中的序号）：\n"
                "/motivation list — 查看当前会话与全局动机\n"
                "/motivation generate — 立即从当前聊天提炼动机\n"
                "/motivation trigger <序号|id> — 投递当前会话动机主动唤醒\n"
                "/motivation done <序号|id> — 标记动机为已完成\n"
                "/motivation pause [序号|id] — 暂停指定或当前会话全部动机\n"
                "/motivation resume [序号|id] — 恢复指定或当前会话全部动机\n"
                "/motivation ignore <序号|id> — 忽略指定动机（兼容 delete）"
            )
            await self.ctx.send.text(help_text, stream_id)
            return True, help_text, True

        if subcmd in {"list", "ls", "查看"}:
            session_items = await store.async_list_motivations(
                scope="session",
                stream_id=stream_id,
                statuses=("active", "paused"),
                limit=10,
            )
            global_items = (
                await store.async_list_motivations(scope="global", statuses=("active",), limit=5)
                if cfg.scope.enable_global
                else []
            )
            stream_name, _ = await self._resolve_stream_info(stream_id)
            lines = [f"【{stream_name} - 局部动机】"]
            if not session_items:
                lines.append("暂无局部动机")
            else:
                for idx, item in enumerate(session_items, start=1):
                    lines.append(
                        f"{idx}. [{item.id}] ({STATUS_LABELS.get(item.status, item.status)}｜"
                        f"{KIND_LABELS.get(item.kind, item.kind)}｜{int(round(item.intensity * 100))}%) "
                        f"{item.title}：{_short_text(item.content)}"
                    )
            if global_items:
                lines.append("\n【全局兴趣动机】")
                for item in global_items:
                    lines.append(
                        f"- [{item.id}] ({KIND_LABELS.get(item.kind, item.kind)}｜{int(round(item.intensity * 100))}%) "
                        f"{item.title}：{_short_text(item.content)}"
                    )
            text = "\n".join(lines)
            await self.ctx.send.text(text, stream_id)
            return True, text, True

        if subcmd in {"generate", "refresh", "生成", "刷新"}:
            stream_name, chat_type = await self._resolve_stream_info(stream_id)
            if chat_type not in {"group", "private"}:
                reply = "无法识别当前会话类型，跳过提炼"
                await self.ctx.send.text(reply, stream_id)
                return False, reply, True
            outcome = await self._require_extractor().extract_for_session(
                stream_id=stream_id,
                stream_name=stream_name,
                chat_type=chat_type,
                force=True,
            )
            if outcome.skipped_reason:
                reply = f"未生成新动机：{outcome.skipped_reason}"
            else:
                reply = (
                    f"已从「{stream_name}」提炼完成：新增 {len(outcome.created)} 条，"
                    f"强化 {len(outcome.reinforced)} 条，完结 {len(outcome.completed)} 条，"
                    f"全局候选 {len(outcome.global_created)} 条。"
                )
            await self.ctx.send.text(reply, stream_id)
            return True, reply, True

        if subcmd in {"trigger", "触发"}:
            if not arg:
                await self.ctx.send.text("用法：/motivation trigger <序号|id>", stream_id)
                return False, "缺少动机 ID", True
            item = await self._resolve_command_target(arg, stream_id=stream_id, allow_global=False)
            if item is None:
                await self.ctx.send.text("未找到当前会话对应的局部动机", stream_id)
                return False, "未找到动机", True
            try:
                result = await self._require_scheduler().trigger_motivation(item.id, actor="command", manual=True)
            except ValueError as exc:
                await self.ctx.send.text(str(exc), stream_id)
                return False, str(exc), True
            reply = (
                f"已为「{item.title}」投递主动唤醒任务（麦麦将结合聊天氛围决定是否开口）。"
                if result is not None
                else f"投递「{item.title}」主动唤醒失败，请检查日志。"
            )
            await self.ctx.send.text(reply, stream_id)
            return result is not None, reply, True

        if subcmd in {"done", "complete", "完成"}:
            if not arg:
                await self.ctx.send.text("用法：/motivation done <序号|id>", stream_id)
                return False, "缺少动机 ID", True
            item = await self._resolve_command_target(arg, stream_id=stream_id, allow_global=True)
            if item is None:
                await self.ctx.send.text("未找到当前会话对应的动机", stream_id)
                return False, "未找到动机", True
            updated = await store.async_set_status(item.id, "completed", actor="command", note="用户命令标记完成")
            reply = f"已标记完成：{updated.title}" if updated else "未找到当前会话对应的动机"
            await self.ctx.send.text(reply, stream_id)
            return updated is not None, reply, True

        if subcmd in {"pause", "暂停"}:
            if arg:
                item = await self._resolve_command_target(arg, stream_id=stream_id, allow_global=True)
                if item is None:
                    await self.ctx.send.text("未找到当前会话对应的动机", stream_id)
                    return False, "未找到动机", True
                updated = await store.async_set_status(item.id, "paused", actor="command")
                reply = f"已暂停动机：{updated.title}" if updated else "未找到当前会话对应的动机"
                await self.ctx.send.text(reply, stream_id)
                return updated is not None, reply, True
            count = await store.async_set_all_paused(paused=True, stream_id=stream_id, actor="command")
            reply = f"已暂停当前会话 {count} 条活跃动机" if count > 0 else "当前会话没有可暂停的活跃动机"
            await self.ctx.send.text(reply, stream_id)
            return count > 0, reply, True

        if subcmd in {"resume", "恢复"}:
            if arg:
                item = await self._resolve_command_target(arg, stream_id=stream_id, allow_global=True)
                if item is None:
                    await self.ctx.send.text("未找到当前会话对应的动机", stream_id)
                    return False, "未找到动机", True
                updated = await store.async_set_status(
                    item.id,
                    "active",
                    actor="command",
                    max_active=cfg.scope.max_active_global if item.scope == "global" else cfg.scope.max_active_per_session,
                )
                reply = f"已恢复动机：{updated.title}" if updated else "未找到当前会话对应的动机"
                await self.ctx.send.text(reply, stream_id)
                return updated is not None, reply, True
            count = await store.async_set_all_paused(paused=False, stream_id=stream_id, actor="command")
            reply = f"已恢复当前会话 {count} 条暂停动机" if count > 0 else "当前会话没有可恢复的暂停动机"
            await self.ctx.send.text(reply, stream_id)
            return count > 0, reply, True

        if subcmd in {"ignore", "delete", "dismiss", "忽略", "删除"}:
            if not arg:
                await self.ctx.send.text("用法：/motivation ignore <序号|id>", stream_id)
                return False, "缺少动机 ID", True
            item = await self._resolve_command_target(arg, stream_id=stream_id, allow_global=True)
            if item is None:
                await self.ctx.send.text("未找到当前会话对应的动机", stream_id)
                return False, "未找到动机", True
            removed = await store.async_delete_or_dismiss(item.id, hard_delete=False, actor="command")
            reply = f"已忽略动机：{item.title}" if removed else "未找到当前会话对应的动机"
            await self.ctx.send.text(reply, stream_id)
            return removed, reply, True

        await self.ctx.send.text("未知子命令，请使用 /motivation help 查看用法", stream_id)
        return False, "未知子命令", True

    # ===== WebUI 首页卡片 =====

    @HomeCard(
        "autonomous_motivation_overview",
        title="自主动机",
        description="麦麦基于群聊与私聊自主生成、演化的局部念头与长期兴趣。",
        content=[
            {
                "type": "markdown",
                "content": (
                    "通过 **双层作用域**（会话局部 + 全局兴趣）持续维护麦麦的内心动机，"
                    "并在对话时无感注入上下文、在合适时机主动唤醒发言。"
                ),
            },
            {
                "type": "list",
                "items": [
                    "异步消息累计提炼 + 后台定时巡检衰减与归纳",
                    "默认严格会话隔离，私聊默认隔离全局池并支持管理员白名单跨群定向",
                    "提供仅限管理员 operator 的 /motivation 命令与 LLM 自主管理工具",
                ],
            },
            {
                "type": "actions",
                "actions": [
                    {"label": "打开动机总览", "url": f"/extensions/{PLUGIN_ID}/dashboard"},
                    {"label": "手动创建动机", "url": f"/extensions/{PLUGIN_ID}/manage"},
                    {"label": "插件配置", "url": f"/plugin-config?plugin={PLUGIN_ID}"},
                ],
            },
        ],
        link_url=f"/extensions/{PLUGIN_ID}/dashboard",
        link_label="查看全部动机",
        icon="sparkles",
        width="large",
        order=110,
    )
    async def home_card_overview(self) -> None:
        return None

    # ===== WebUI 声明式页面 API =====

    @API("webui_dashboard", description="获取自主动机总览仪表盘数据", version="1")
    async def webui_dashboard(self) -> Dict[str, Any]:
        store = self._require_store()
        cfg = self._cfg()
        summary = await store.async_count_summary()
        active_items = await store.async_list_motivations(statuses=("active", "paused"), limit=100)
        archived_items = await store.async_list_motivations(
            statuses=("completed", "expired", "dismissed"),
            limit=50,
        )
        events = await store.async_list_events(limit=40)
        activities = await store.async_list_session_activities(limit=100)
        today_triggers = await store.async_count_today_proactive_triggers()

        kind_counts: Dict[str, int] = {KIND_LABELS[kind]: 0 for kind in KINDS}
        for item in active_items:
            label = KIND_LABELS.get(item.kind, item.kind)
            kind_counts[label] = kind_counts.get(label, 0) + 1

        return {
            "active_session_count": summary["active_session"],
            "active_global_count": summary["active_global"],
            "today_triggers": today_triggers,
            "daily_trigger_limit": f"{today_triggers} / {cfg.proactive.max_daily_triggers}",
            "tracked_stream_count": summary["tracked_streams"],
            "last_job_summary": self._last_job_summary,
            "active_rows": [item.to_webui_row(_format_timestamp) for item in active_items],
            "archived_rows": [item.to_webui_row(_format_timestamp) for item in archived_items],
            "event_rows": [event.to_webui_row(_format_timestamp) for event in events],
            "session_rows": [activity.to_webui_row(_format_timestamp) for activity in activities],
            "kind_chart": [{"kind": label, "count": count} for label, count in kind_counts.items()],
        }

    @API("webui_scan_now", description="后台提交扫描近期活跃会话并提炼动机任务", version="1")
    async def webui_scan_now(self) -> Dict[str, Any]:
        async def _scan() -> str:
            store = self._require_store()
            extractor = self._require_extractor()
            activities = await store.async_list_session_activities(limit=20)
            scanned = 0
            created_total = 0
            reinforced_total = 0
            skipped_total = 0
            for activity in activities:
                if not self._is_stream_allowed(activity.stream_id, activity.chat_type):
                    continue
                if activity.last_message_at <= 0:
                    continue
                outcome = await extractor.extract_for_session(
                    stream_id=activity.stream_id,
                    stream_name=activity.stream_name,
                    chat_type=activity.chat_type,
                    force=True,
                )
                scanned += 1
                if outcome.skipped_reason:
                    skipped_total += 1
                else:
                    created_total += len(outcome.created) + len(outcome.global_created)
                    reinforced_total += len(outcome.reinforced)
            return f"扫描 {scanned} 个会话，新增 {created_total}，强化 {reinforced_total}，跳过/失败 {skipped_total}"

        return self._submit_webui_job("扫描活跃会话", _scan)

    @API("webui_tick_now", description="后台提交一轮衰减、全局归纳与主动唤醒评估任务", version="1")
    async def webui_tick_now(self) -> Dict[str, Any]:
        async def _tick() -> str:
            res = await self._require_scheduler().run_tick(force_global_synthesis=True)
            if "skipped" in res:
                return str(res["skipped"])
            triggered = res.get("proactive_triggered")
            triggered_note = f"唤醒「{triggered['stream_name']}」" if isinstance(triggered, dict) else "未触发唤醒"
            return (
                f"衰减 {res['decayed']}，过期 {res['expired']}，"
                f"全局新增 {res['global_created']}，{triggered_note}"
            )

        return self._submit_webui_job("巡检与唤醒评估", _tick)

    @API("webui_create_motivation", description="在 WebUI 手动创建一条动机", version="1")
    async def webui_create_motivation(
        self,
        scope: str = "global",
        stream_name_query: str = "",
        title: str = "",
        content: str = "",
        kind: str = "curiosity",
        trigger_hint: str = "",
        intensity_pct: Union[str, int] = "70",
        urgency_pct: Union[str, int] = "40",
        proactive_ready: bool = False,
    ) -> Dict[str, Any]:
        clean_title = title.strip()
        clean_content = content.strip()
        if not clean_title or not clean_content:
            raise ValueError("标题和内容不能为空")
        if kind not in KINDS:
            raise ValueError("不支持的动机类型")
        intensity = _parse_int_pct(intensity_pct, "动机强度")
        urgency = _parse_int_pct(urgency_pct, "紧迫度")
        store = self._require_store()
        cfg = self._cfg()

        if scope == "global":
            similar = await store.async_find_similar_active(
                scope="global",
                stream_id=GLOBAL_STREAM_ID,
                title=clean_title,
                content=clean_content,
            )
            if similar is not None and similar.status == "active":
                updated = await store.async_reinforce(
                    similar.id,
                    intensity_delta=0.1,
                    urgency_delta=0.0,
                    proactive_ready=False,
                    note="WebUI 创建相似动机，已合并强化",
                    ttl_hours=cfg.lifecycle.global_ttl_hours,
                    actor="webui",
                )
                return {
                    "created": False,
                    "reinforced": True,
                    "id": updated.id if updated else similar.id,
                    "stream_name": GLOBAL_STREAM_NAME,
                }
            created = await store.async_create(
                scope="global",
                stream_id=GLOBAL_STREAM_ID,
                stream_name=GLOBAL_STREAM_NAME,
                chat_type="global",
                title=clean_title,
                content=clean_content,
                kind=kind,
                trigger_hint=trigger_hint.strip(),
                intensity=intensity,
                urgency=urgency,
                proactive_ready=False,
                ttl_hours=cfg.lifecycle.global_ttl_hours,
                actor="webui",
                max_active=cfg.scope.max_active_global,
            )
            result: Dict[str, Any] = {"created": True, "id": created.id, "stream_name": created.stream_name}
            if proactive_ready:
                result["warning"] = "全局兴趣不绑定具体聊天流，已忽略主动唤醒开关；如需主动开口请选会话局部。"
            return result

        query = stream_name_query.strip()
        if not query:
            raise ValueError("创建会话局部动机时必须填写目标群聊/私聊名称关键词")
        matched, candidates = await self._resolve_target_stream(query, allow_all_for_admin=True)
        if candidates:
            names = "、".join(item["stream_name"] for item in candidates[:5])
            raise ValueError(f"「{query}」匹配到多个聊天流（{names}），请填写更精确的名称")
        if matched is None:
            raise ValueError(f"未找到匹配「{query}」的真实聊天流")

        similar = await store.async_find_similar_active(
            scope="session",
            stream_id=matched["stream_id"],
            title=clean_title,
            content=clean_content,
        )
        if similar is not None and similar.status == "active":
            updated = await store.async_reinforce(
                similar.id,
                intensity_delta=0.1,
                urgency_delta=0.05,
                proactive_ready=True if proactive_ready else None,
                note="WebUI 创建相似动机，已合并强化",
                ttl_hours=cfg.lifecycle.default_ttl_hours,
                actor="webui",
            )
            return {
                "created": False,
                "reinforced": True,
                "id": updated.id if updated else similar.id,
                "stream_name": matched["stream_name"],
            }

        await self._seed_target_activity(
            stream_id=matched["stream_id"],
            stream_name=matched["stream_name"],
            chat_type=matched["chat_type"],
            platform=matched["platform"],
        )
        created = await store.async_create(
            scope="session",
            stream_id=matched["stream_id"],
            stream_name=matched["stream_name"],
            chat_type=matched["chat_type"],
            title=clean_title,
            content=clean_content,
            kind=kind,
            trigger_hint=trigger_hint.strip(),
            intensity=intensity,
            urgency=urgency,
            proactive_ready=proactive_ready,
            ttl_hours=cfg.lifecycle.default_ttl_hours,
            actor="webui",
            max_active=cfg.scope.max_active_per_session,
        )
        return {"created": True, "id": created.id, "stream_name": created.stream_name}

    @API("webui_complete_motivation", description="在 WebUI 将选中动机标记为已完成", version="1")
    async def webui_complete_motivation(self, motivation_id: str) -> Dict[str, Any]:
        updated = await self._require_store().async_set_status(
            motivation_id.strip(),
            "completed",
            actor="webui",
            note="WebUI 手动完成",
        )
        if updated is None:
            raise ValueError("动机不存在或已被删除")
        return {"completed": True, "id": updated.id}

    @API("webui_toggle_pause_motivation", description="在 WebUI 切换选中动机的暂停/活跃状态", version="1")
    async def webui_toggle_pause_motivation(self, motivation_id: str) -> Dict[str, Any]:
        store = self._require_store()
        existing = await store.async_get_motivation(motivation_id.strip())
        if existing is None:
            raise ValueError("动机不存在或已被删除")
        if existing.status not in {"active", "paused"}:
            raise ValueError(f"已归档动机（{STATUS_LABELS.get(existing.status, existing.status)}）不能切换暂停状态")
        target = "active" if existing.status == "paused" else "paused"
        cfg = self._cfg()
        updated = await store.async_set_status(
            existing.id,
            target,
            actor="webui",
            note="WebUI 切换暂停状态",
            max_active=cfg.scope.max_active_global if existing.scope == "global" else cfg.scope.max_active_per_session,
        )
        return {"status": updated.status if updated else target, "id": existing.id}

    @API("webui_trigger_motivation", description="在 WebUI 立即触发选中局部动机的主动唤醒", version="1")
    async def webui_trigger_motivation(self, motivation_id: str) -> Dict[str, Any]:
        result = await self._require_scheduler().trigger_motivation(
            motivation_id.strip(),
            actor="webui",
            manual=True,
        )
        if result is None:
            raise ValueError("主动唤醒投递失败，请查看宿主日志")
        return {"triggered": True, **result}

    @API("webui_dismiss_motivation", description="在 WebUI 忽略并归档选中动机", version="1")
    async def webui_dismiss_motivation(self, motivation_id: str) -> Dict[str, Any]:
        ok = await self._require_store().async_delete_or_dismiss(
            motivation_id.strip(),
            hard_delete=False,
            actor="webui",
            note="WebUI 手动忽略",
        )
        if not ok:
            raise ValueError("动机不存在或已被删除")
        return {"dismissed": True, "id": motivation_id.strip()}

    @API("webui_purge_archived", description="在 WebUI 清空所有已归档的历史动机", version="1")
    async def webui_purge_archived(self) -> Dict[str, Any]:
        removed = await self._require_store().async_purge_archived(actor="webui")
        return {"removed": removed}


def create_plugin() -> AutonomousMotivationPlugin:
    """创建自主动机插件实例。"""
    return AutonomousMotivationPlugin()
