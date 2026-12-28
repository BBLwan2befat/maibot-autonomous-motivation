"""后台巡检调度器：执行动机衰减过期、定时补提炼、全局归纳与主动唤醒评估。"""

from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Union

import asyncio
import time

from maibot_sdk import PluginContext

from .config import AutonomousMotivationConfig
from .extractor import MotivationExtractor
from .models import Motivation
from .prompt_builder import build_proactive_intent_payload
from .store import MotivationStore


def parse_message_timestamp(raw_msg: Any) -> float:
    """从宿主消息字典中解析 Unix 秒级时间戳，支持数值或 ISO-8601 字符串。"""
    if not isinstance(raw_msg, dict):
        return 0.0
    for field in ("timestamp", "received_at"):
        value = raw_msg.get(field)
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            if value > 0:
                return float(value)
            continue
        if isinstance(value, str):
            text = value.strip()
            if not text:
                continue
            try:
                numeric = float(text)
            except ValueError:
                pass
            else:
                if numeric > 0:
                    return numeric
                continue
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
                return parsed.timestamp()
            except ValueError:
                continue
    return 0.0


def is_in_quiet_hours(hour: int, start_hour: int, end_hour: int) -> bool:
    """判断当前小时是否处于免打扰时段（正确支持跨午夜，如 23 -> 8）。"""
    if start_hour == end_hour:
        return False
    if start_hour < end_hour:
        return start_hour <= hour < end_hour
    return hour >= start_hour or hour < end_hour


class MotivationScheduler:
    """管理自主动机的后台巡检与串行主动唤醒投递。"""

    def __init__(
        self,
        *,
        ctx: PluginContext,
        store: MotivationStore,
        extractor: MotivationExtractor,
        get_config: Callable[[], AutonomousMotivationConfig],
        is_stream_allowed: Callable[[str, str], bool],
    ) -> None:
        self._ctx = ctx
        self._store = store
        self._extractor = extractor
        self._get_config = get_config
        self._is_stream_allowed = is_stream_allowed
        self._task: Optional[asyncio.Task[None]] = None
        self._stop_event = asyncio.Event()
        self._lifecycle_lock = asyncio.Lock()
        self._tick_lock = asyncio.Lock()
        # 所有自动与手动主动唤醒入口共享同一把投递锁，避免重复入队。
        self._trigger_lock = asyncio.Lock()

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        """启动后台巡检循环（幂等）。"""
        if self.is_running:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop(), name="autonomous_motivation_scheduler")

    async def stop(self) -> None:
        """停止后台巡检循环并等待退出。"""
        self._stop_event.set()
        if self._task is not None:
            task = self._task
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            if self._task is task:
                self._task = None

    async def reconcile(self, enabled: bool) -> None:
        """串行化热重载时的调度器启停协调，防止快速禁用→启用丢失重启。"""
        async with self._lifecycle_lock:
            if enabled:
                self.start()
            else:
                await self.stop()

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            config = self._get_config()
            interval = max(int(config.lifecycle.tick_interval_seconds), 30)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
                return
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                return

            try:
                await self.run_tick()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                self._ctx.logger.error(f"[autonomous_motivation] 后台巡检异常: {exc}", exc_info=True)

    async def run_tick(
        self,
        *,
        force_global_synthesis: bool = False,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """执行单轮巡检：衰减过期 -> 补提炼 -> 全局归纳 -> 主动唤醒评估。"""
        async with self._tick_lock:
            config = self._get_config()
            if not config.plugin.enabled:
                return {"skipped": "插件未启用"}

            ts = time.time() if now is None else float(now)
            decay_stats = await self._store.async_apply_decay_and_expire(
                decay_per_hour=config.lifecycle.decay_per_hour,
                expire_intensity_threshold=config.lifecycle.expire_intensity_threshold,
                now=ts,
            )

            extracted_streams = await self._run_periodic_extractions(config=config, now=ts)
            global_outcome = await self._extractor.synthesize_global_interests(force=force_global_synthesis)
            triggered = await self._evaluate_and_trigger_proactive(config=self._get_config(), now=ts)

            return {
                "decayed": decay_stats["decayed"],
                "expired": decay_stats["expired"],
                "extracted_streams": extracted_streams,
                "global_created": len(global_outcome.global_created),
                "global_reinforced": len(global_outcome.reinforced),
                "proactive_triggered": triggered,
            }

    async def _run_periodic_extractions(
        self,
        *,
        config: AutonomousMotivationConfig,
        now: float,
    ) -> List[str]:
        activities = await self._store.async_list_session_activities(limit=40)
        extracted_names: List[str] = []
        for activity in activities:
            if not self._is_stream_allowed(activity.stream_id, activity.chat_type):
                continue
            if activity.pending_message_count < config.extraction.min_periodic_messages:
                continue
            if now - activity.last_extracted_at < config.extraction.periodic_extract_interval_seconds:
                continue
            outcome = await self._extractor.extract_for_session(
                stream_id=activity.stream_id,
                stream_name=activity.stream_name,
                chat_type=activity.chat_type,
                force=False,
            )
            if not outcome.skipped_reason:
                extracted_names.append(activity.stream_name)
        return extracted_names

    async def _evaluate_and_trigger_proactive(
        self,
        *,
        config: AutonomousMotivationConfig,
        now: float,
    ) -> Optional[Dict[str, str]]:
        proactive_cfg = config.proactive
        if not config.plugin.enabled or not proactive_cfg.enabled or proactive_cfg.max_daily_triggers <= 0:
            return None

        current_hour = datetime.fromtimestamp(now).hour
        if is_in_quiet_hours(current_hour, proactive_cfg.quiet_hours_start, proactive_cfg.quiet_hours_end):
            return None

        today_count = await self._store.async_count_today_proactive_triggers(now=now)
        if today_count >= proactive_cfg.max_daily_triggers:
            return None

        candidates = await self._store.async_list_proactive_candidates(
            min_intensity=proactive_cfg.min_proactive_intensity,
            min_urgency=proactive_cfg.min_proactive_urgency,
            max_proactive_count=proactive_cfg.max_proactive_per_motivation,
            limit=50,
        )
        if not candidates:
            return None

        activity_map = await self._store.async_get_session_activities_by_ids(
            [item.stream_id for item in candidates]
        )

        min_idle_sec = proactive_cfg.min_idle_minutes * 60.0
        max_idle_sec = proactive_cfg.max_idle_hours * 3600.0
        bot_silence_sec = proactive_cfg.bot_silence_minutes * 60.0
        cooldown_sec = proactive_cfg.stream_cooldown_minutes * 60.0

        eligible: List[tuple[float, Motivation]] = []
        for item in candidates:
            if not self._is_stream_allowed(item.stream_id, item.chat_type):
                continue

            activity = activity_map.get(item.stream_id)
            if activity is None or activity.last_message_at <= 0:
                recent = await self._ctx.message.get_recent(chat_id=item.stream_id, limit=1)
                latest_ts = (
                    max((parse_message_timestamp(msg) for msg in recent), default=0.0)
                    if isinstance(recent, list)
                    else 0.0
                )
                if latest_ts > 0:
                    seeded = await self._store.async_seed_session_activity(
                        stream_id=item.stream_id,
                        stream_name=item.stream_name,
                        chat_type=item.chat_type,
                        platform=activity.platform if activity is not None else "",
                        last_message_at=latest_ts,
                    )
                    activity_map[item.stream_id] = seeded
                    activity = seeded
            if activity is None or activity.last_message_at <= 0:
                continue
            idle_sec = now - activity.last_message_at
            if idle_sec < min_idle_sec or idle_sec > max_idle_sec:
                continue
            if activity.last_bot_message_at > 0 and (now - activity.last_bot_message_at) < bot_silence_sec:
                continue
            if activity.last_proactive_at > 0 and (now - activity.last_proactive_at) < cooldown_sec:
                continue

            score = item.intensity * 0.6 + item.urgency * 0.4
            eligible.append((score, item))

        if not eligible:
            return None

        eligible.sort(key=lambda pair: pair[0], reverse=True)
        _, selected = eligible[0]
        return await self.trigger_motivation(selected.id, actor="scheduler", manual=False, now=now)

    async def trigger_motivation(
        self,
        motivation: Union[Motivation, str],
        *,
        actor: str = "manual",
        manual: bool = True,
        now: Optional[float] = None,
    ) -> Optional[Dict[str, str]]:
        """在统一投递锁内重读状态、校验权限与配额后向 Maisaka 投递主动唤醒任务。"""
        motivation_id = motivation.id if isinstance(motivation, Motivation) else str(motivation).strip()
        if not motivation_id:
            raise ValueError("缺少动机 ID")

        async with self._trigger_lock:
            ts = time.time() if now is None else float(now)
            config = self._get_config()
            if not config.plugin.enabled:
                raise ValueError("插件当前未启用")
            if not config.proactive.enabled:
                if manual:
                    raise ValueError("主动唤醒功能当前未启用")
                return None

            fresh = await self._store.async_get_motivation(motivation_id)
            if fresh is None:
                raise ValueError(f"未找到动机: {motivation_id}")
            if fresh.scope != "session":
                raise ValueError("全局兴趣动机没有绑定具体聊天流，无法直接主动唤醒")
            if fresh.status != "active":
                raise ValueError(f"仅活跃状态的动机可触发主动唤醒（当前状态：{fresh.status}）")
            if not self._is_stream_allowed(fresh.stream_id, fresh.chat_type):
                raise ValueError("目标聊天流当前已被禁用或不在白名单中")

            if not manual:
                proactive_cfg = config.proactive
                if not proactive_cfg.enabled or proactive_cfg.max_daily_triggers <= 0:
                    return None
                if is_in_quiet_hours(datetime.fromtimestamp(ts).hour, proactive_cfg.quiet_hours_start, proactive_cfg.quiet_hours_end):
                    return None
                if await self._store.async_count_today_proactive_triggers(now=ts) >= proactive_cfg.max_daily_triggers:
                    return None
                if not fresh.proactive_ready or fresh.proactive_count >= proactive_cfg.max_proactive_per_motivation:
                    return None
                if fresh.intensity < proactive_cfg.min_proactive_intensity or fresh.urgency < proactive_cfg.min_proactive_urgency:
                    return None
                activity = await self._store.async_get_session_activity(fresh.stream_id)
                if activity is not None and activity.last_proactive_at > 0:
                    if (ts - activity.last_proactive_at) < proactive_cfg.stream_cooldown_minutes * 60.0:
                        return None

            intent, reason, priority, metadata = build_proactive_intent_payload(fresh)
            result = await self._ctx.maisaka.proactive.trigger(
                stream_id=fresh.stream_id,
                intent=intent,
                reason=reason,
                priority=priority,
                metadata=metadata,
            )
            if not isinstance(result, dict) or not result.get("success", False):
                error_msg = str(result.get("error", "主动唤醒失败")) if isinstance(result, dict) else "返回格式异常"
                self._ctx.logger.warning(
                    f"[autonomous_motivation] 主动唤醒投递失败 ({fresh.stream_name}, {fresh.id}): {error_msg}"
                )
                return None

            task_id = str(result.get("task_id") or "")
            try:
                await self._store.async_record_proactive_trigger(
                    motivation_id=fresh.id,
                    stream_id=fresh.stream_id,
                    actor=actor,
                    detail=f"主动唤醒已入队（task_id={task_id}）" if task_id else "主动唤醒已入队",
                    now=ts,
                )
            except Exception as exc:
                self._ctx.logger.error(
                    f"[autonomous_motivation] 宿主已接收唤醒任务但本地记账失败 "
                    f"(motivation_id={fresh.id}, task_id={task_id}): {exc}",
                    exc_info=True,
                )
            return {
                "motivation_id": fresh.id,
                "stream_name": fresh.stream_name,
                "title": fresh.title,
                "task_id": task_id,
            }
