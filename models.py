"""自主动机插件的核心数据模型与常量定义。"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import math

GLOBAL_STREAM_ID = "__global__"
GLOBAL_STREAM_NAME = "全局兴趣"

SCOPES: Tuple[str, ...] = ("session", "global")
CHAT_TYPES: Tuple[str, ...] = ("group", "private", "global")
KINDS: Tuple[str, ...] = (
    "curiosity",
    "social_followup",
    "topic_share",
    "personal_goal",
    "playful_impulse",
)
STATUSES: Tuple[str, ...] = (
    "active",
    "paused",
    "completed",
    "expired",
    "dismissed",
)

SCOPE_LABELS: Dict[str, str] = {
    "session": "会话局部",
    "global": "全局兴趣",
}

CHAT_TYPE_LABELS: Dict[str, str] = {
    "group": "群聊",
    "private": "私聊",
    "global": "全局",
}

KIND_LABELS: Dict[str, str] = {
    "curiosity": "好奇追问",
    "social_followup": "关系跟进",
    "topic_share": "话题分享",
    "personal_goal": "个人目标",
    "playful_impulse": "玩心冲动",
}

STATUS_LABELS: Dict[str, str] = {
    "active": "活跃",
    "paused": "暂停",
    "completed": "已完成",
    "expired": "已淡忘沉睡",
    "dismissed": "已忽略",
}

EVENT_TYPE_LABELS: Dict[str, str] = {
    "created": "新增",
    "reinforced": "强化",
    "updated": "更新",
    "active": "恢复活跃",
    "paused": "暂停",
    "completed": "完成",
    "expired": "过期归档",
    "dismissed": "忽略归档",
    "recalled": "忽然想起",
    "deleted": "删除",
    "purged": "清理归档",
    "proactive_triggered": "主动唤醒",
}

ACTOR_LABELS: Dict[str, str] = {
    "extractor": "自动提炼",
    "synthesizer": "全局归纳",
    "scheduler": "后台巡检",
    "bot": "麦麦自主",
    "command": "聊天命令",
    "webui": "WebUI 操作",
    "user": "用户",
    "system": "系统",
}


def clamp_unit(value: Any, default: float = 0.5) -> float:
    """将输入值规范化为 [0.0, 1.0] 区间内的有限浮点数（拒绝 NaN/Inf）。"""
    if isinstance(value, bool):
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(numeric):
        return default
    if numeric < 0.0:
        return 0.0
    if numeric > 1.0:
        return 1.0
    return round(numeric, 4)


def parse_bool_strict(value: Any, default: bool = False) -> bool:
    """严格解析布尔值，避免将字符串 "false" 错误转为 True。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off", ""}:
            return False
    return default


def format_stream_display_name(
    *,
    stream_id: str,
    chat_type: str,
    group_name: str = "",
    user_nickname: str = "",
    user_cardname: str = "",
    fallback_name: str = "",
) -> str:
    """生成可读的聊天流展示名称（优先群名或“xxx的私聊”）。"""
    if chat_type == "global" or stream_id == GLOBAL_STREAM_ID:
        return GLOBAL_STREAM_NAME
    if chat_type == "group":
        cleaned_group = group_name.strip()
        if cleaned_group:
            return cleaned_group
    if chat_type == "private":
        nickname = user_cardname.strip() or user_nickname.strip()
        if nickname:
            return nickname if nickname.endswith("的私聊") else f"{nickname}的私聊"
    cleaned_fallback = fallback_name.strip()
    if cleaned_fallback:
        return cleaned_fallback
    return "未知群聊" if chat_type == "group" else "未知私聊"


@dataclass(slots=True)
class Motivation:
    """单条自主动机记录。"""

    id: str
    scope: str
    stream_id: str
    stream_name: str
    chat_type: str
    title: str
    content: str
    kind: str
    trigger_hint: str
    source_excerpt: str
    intensity: float
    urgency: float
    proactive_ready: bool
    status: str
    proactive_count: int
    mention_count: int
    created_at: float
    updated_at: float
    last_reinforced_at: float
    last_proactive_at: float
    expires_at: float
    last_decayed_at: float = 0.0
    last_recalled_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """导出完整字典表示。"""
        return {
            "id": self.id,
            "scope": self.scope,
            "scope_label": SCOPE_LABELS.get(self.scope, self.scope),
            "stream_id": self.stream_id,
            "stream_name": self.stream_name,
            "chat_type": self.chat_type,
            "chat_type_label": CHAT_TYPE_LABELS.get(self.chat_type, self.chat_type),
            "title": self.title,
            "content": self.content,
            "kind": self.kind,
            "kind_label": KIND_LABELS.get(self.kind, self.kind),
            "trigger_hint": self.trigger_hint,
            "source_excerpt": self.source_excerpt,
            "intensity": round(self.intensity, 3),
            "urgency": round(self.urgency, 3),
            "proactive_ready": self.proactive_ready,
            "status": self.status,
            "status_label": STATUS_LABELS.get(self.status, self.status),
            "proactive_count": self.proactive_count,
            "mention_count": self.mention_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_reinforced_at": self.last_reinforced_at,
            "last_proactive_at": self.last_proactive_at,
            "last_decayed_at": self.last_decayed_at,
            "last_recalled_at": self.last_recalled_at,
            "expires_at": self.expires_at,
        }

    def to_webui_row(self, format_ts: Any) -> Dict[str, Any]:
        """导出供 WebUI 表格与详情弹窗使用的精简标量行。"""
        return {
            "id": self.id,
            "scope_label": SCOPE_LABELS.get(self.scope, self.scope),
            "stream_name": self.stream_name,
            "chat_type_label": CHAT_TYPE_LABELS.get(self.chat_type, self.chat_type),
            "title": self.title,
            "content": self.content,
            "kind_label": KIND_LABELS.get(self.kind, self.kind),
            "trigger_hint": self.trigger_hint or "无",
            "source_excerpt": self.source_excerpt or "无",
            "intensity_pct": f"{int(round(self.intensity * 100))}%",
            "urgency_pct": f"{int(round(self.urgency * 100))}%",
            "proactive_label": "是" if self.proactive_ready else "否",
            "status_label": STATUS_LABELS.get(self.status, self.status),
            "proactive_count": self.proactive_count,
            "mention_count": self.mention_count,
            "created_at_text": format_ts(self.created_at),
            "updated_at_text": format_ts(self.updated_at),
            "expires_at_text": format_ts(self.expires_at) if self.expires_at > 0 else "永久",
        }


@dataclass(slots=True)
class MotivationEvent:
    """动机生命周期事件记录。"""

    id: int
    motivation_id: str
    motivation_title: str
    event_type: str
    actor: str
    stream_name: str
    detail: str
    created_at: float

    def to_webui_row(self, format_ts: Any) -> Dict[str, Any]:
        """导出供 WebUI 事件表格使用的行字典。"""
        return {
            "id": self.id,
            "motivation_id": self.motivation_id,
            "motivation_title": self.motivation_title,
            "event_type": self.event_type,
            "event_type_label": EVENT_TYPE_LABELS.get(self.event_type, self.event_type),
            "actor": self.actor,
            "actor_label": ACTOR_LABELS.get(self.actor, self.actor),
            "stream_name": self.stream_name,
            "detail": self.detail,
            "created_at_text": format_ts(self.created_at),
        }


@dataclass(slots=True)
class SessionActivity:
    """聊天流活跃度与提取/唤醒进度记录。"""

    stream_id: str
    stream_name: str
    chat_type: str
    platform: str
    pending_message_count: int
    last_message_at: float
    last_bot_message_at: float
    last_extracted_at: float
    last_proactive_at: float

    def to_webui_row(self, format_ts: Any) -> Dict[str, Any]:
        """导出供 WebUI 聊天流活跃表使用的行字典。"""
        return {
            "stream_id": self.stream_id,
            "stream_name": self.stream_name,
            "chat_type_label": CHAT_TYPE_LABELS.get(self.chat_type, self.chat_type),
            "platform": self.platform,
            "pending_message_count": self.pending_message_count,
            "last_message_at_text": format_ts(self.last_message_at),
            "last_bot_message_at_text": format_ts(self.last_bot_message_at),
            "last_extracted_at_text": format_ts(self.last_extracted_at),
            "last_proactive_at_text": format_ts(self.last_proactive_at),
        }


@dataclass(slots=True)
class ExtractionOutcome:
    """单次动机提炼的结果汇总。"""

    created: List[str] = field(default_factory=list)
    reinforced: List[str] = field(default_factory=list)
    completed: List[str] = field(default_factory=list)
    global_created: List[str] = field(default_factory=list)
    rejected_ungrounded: int = 0
    skipped_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """导出可序列化字典。"""
        return {
            "created": list(self.created),
            "reinforced": list(self.reinforced),
            "completed": list(self.completed),
            "global_created": list(self.global_created),
            "rejected_ungrounded": self.rejected_ungrounded,
            "skipped_reason": self.skipped_reason,
        }
