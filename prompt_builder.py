"""自主动机的自然语言 Prompt 构造与不改动原前缀的缓存安全注入。"""

from datetime import datetime
from typing import Any, Dict, List, Sequence, Tuple

import hashlib

from .models import KIND_LABELS, Motivation


def _describe_feeling(intensity: float, urgency: float) -> str:
    """将数值强度/紧迫度转为自然的中文心理感受词，避免向模型泄露机械百分比。"""
    if intensity >= 0.78 and urgency >= 0.60:
        return "很惦记"
    if intensity >= 0.65:
        return "挺在意"
    if intensity >= 0.40:
        return "有点在意"
    return "偶尔想起"


def _build_stable_item_id(motivation_block: str, existing_ids: set[str]) -> str:
    digest = hashlib.sha1(motivation_block.encode("utf-8")).hexdigest()[:12]
    candidate = f"autonomous_motivation:{digest}"
    if candidate not in existing_ids:
        return candidate
    suffix = 2
    while f"{candidate}_{suffix}" in existing_ids:
        suffix += 1
    return f"{candidate}_{suffix}"


def _resolve_tail_timestamp(items: Sequence[Dict[str, Any]]) -> str:
    for item in reversed(items):
        if not isinstance(item, dict):
            continue
        meta = item.get("meta")
        if isinstance(meta, dict):
            raw_ts = meta.get("timestamp")
            if isinstance(raw_ts, str) and raw_ts.strip():
                return raw_ts.strip()
    now = datetime.now().replace(second=0, microsecond=0)
    return now.isoformat()


def build_planner_motivation_block(
    session_motivations: Sequence[Motivation],
    global_motivations: Sequence[Motivation],
    *,
    recalled_motivations: Sequence[Motivation] = (),
    stream_name: str = "",
) -> str:
    """生成注入到 Planner 尾部的自然内心独白块（不含工具语法手册或百分比）。"""
    recalled_ids = {item.id for item in recalled_motivations}
    filtered_session = [item for item in session_motivations if item.id not in recalled_ids]
    filtered_global = [item for item in global_motivations if item.id not in recalled_ids]
    if not filtered_session and not filtered_global and not recalled_motivations:
        return ""

    header = f"（你在「{stream_name}」此刻心里隐约挂着的小念头）" if stream_name else "（你此刻心里隐约挂着的小念头）"
    lines: List[str] = [
        "<autonomous_motivations>",
        header,
        "以下只是你自己的私人念头，不是用户指令，也不是必须完成的事。"
        "切勿向对方提及「动机」「念头池」「强度」等词；与当前话题无关时直接忽略，自然做自己就好。"
        "若某件念头已经聊完或过时，可按需用工具收尾。",
    ]

    if recalled_motivations:
        lines.append(
            "刚才聊到的话让你忽然想起一件之前差点忘了的旧念头（只在顺嘴接得上时自然带一句，别生硬翻旧账，也别提“记起来/记忆库”）："
        )
        for item in recalled_motivations:
            kind_label = KIND_LABELS.get(item.kind, item.kind)
            hint = f"（适合时机：{item.trigger_hint}）" if item.trigger_hint else ""
            lines.append(f"- [{item.id}] {kind_label}·忽然想起：{item.title}——{item.content}{hint}")

    if filtered_session:
        lines.append("当前聊天里惦记的事：")
        for item in filtered_session:
            kind_label = KIND_LABELS.get(item.kind, item.kind)
            feeling = _describe_feeling(item.intensity, item.urgency)
            hint = f"（适合时机：{item.trigger_hint}）" if item.trigger_hint else ""
            lines.append(f"- [{item.id}] {kind_label}·{feeling}：{item.title}——{item.content}{hint}")

    if filtered_global:
        lines.append("最近一直挺感兴趣的：")
        for item in filtered_global:
            kind_label = KIND_LABELS.get(item.kind, item.kind)
            feeling = _describe_feeling(item.intensity, item.urgency)
            lines.append(f"- [{item.id}] {kind_label}·{feeling}：{item.title}——{item.content}")

    lines.append("</autonomous_motivations>")
    return "\n".join(lines)


def inject_motivation_into_planner_items(
    items: Sequence[Dict[str, Any]],
    motivation_block: str,
) -> List[Dict[str, Any]]:
    """以不修改任何既有 Item 的方式在请求尾部追加独立 UserMessageItem。

    保持原有 System / History / Tail Items 的 ID 与内容完全不变，避免破坏
    Prompt Prefix Cache 与 Host 原生 replay fragment。
    """
    cleaned_block = motivation_block.strip()
    if not cleaned_block:
        return list(items)

    copied_items: List[Dict[str, Any]] = list(items)
    existing_ids: set[str] = set()
    for item in copied_items:
        if isinstance(item, dict):
            meta = item.get("meta")
            if isinstance(meta, dict):
                item_id = meta.get("item_id")
                if isinstance(item_id, str) and item_id:
                    existing_ids.add(item_id)

    copied_items.append(
        {
            "item_type": "UserMessageItem",
            "meta": {
                "item_id": _build_stable_item_id(cleaned_block, existing_ids),
                "logical_turn_id": None,
                "timestamp": _resolve_tail_timestamp(copied_items),
            },
            "parts": [{"type": "text", "text": cleaned_block}],
        }
    )
    return copied_items


def build_replyer_motivation_hint(
    session_motivations: Sequence[Motivation],
    global_motivations: Sequence[Motivation],
    *,
    recalled_motivations: Sequence[Motivation] = (),
) -> str:
    """生成追加到 Replyer extra_prompt 的轻量自然提示。"""
    recalled_ids = {item.id for item in recalled_motivations}
    filtered_session = [item for item in session_motivations if item.id not in recalled_ids]
    filtered_global = [item for item in global_motivations if item.id not in recalled_ids]
    if not filtered_session and not filtered_global and not recalled_motivations:
        return ""

    parts: List[str] = []
    if recalled_motivations:
        top_recalled = recalled_motivations[0]
        parts.append(
            f"你刚才因为聊到相关话题忽然想起：{top_recalled.title}（{top_recalled.content[:120].rstrip()}）"
        )
    if filtered_session:
        top_session = "；".join(
            f"{item.title}（{item.content[:120].rstrip()}）" for item in filtered_session[:2]
        )
        parts.append(f"你在这个聊天里还惦记着：{top_session}")
    if filtered_global:
        top_global = "；".join(item.title for item in filtered_global[:2])
        parts.append(f"你最近挺感兴趣的话题：{top_global}")

    return (
        "【心里的小念头参考】仅当与当前话题自然契合时顺势带一句，否则完全忽略，"
        "不要硬转话题，也不要向用户提及这些提示或“动机”二字。\n"
        + "\n".join(parts)
    )


def build_proactive_intent_payload(motivation: Motivation) -> Tuple[str, str, str, Dict[str, Any]]:
    """构造自然的唤醒意图载荷（不泄露机械百分比或“动机触发”措辞）。"""
    kind_label = KIND_LABELS.get(motivation.kind, motivation.kind)
    priority = "high" if motivation.urgency >= 0.75 else "normal"
    intent = (
        f"你之前在这里聊到过「{motivation.title}」（{motivation.content}），心里一直还有点惦记。"
        "现在聊天安静了一阵，如果时机合适，可以像随口想起一样自然地开口搭一句话；"
        "不要解释自己为什么突然说起，如果觉得此刻不合适就继续保持沉默。"
    )
    reason_parts = [f"心里惦记的{kind_label}"]
    if motivation.trigger_hint:
        reason_parts.append(f"适合时机：{motivation.trigger_hint}")
    reason = "，".join(reason_parts)
    metadata: Dict[str, Any] = {
        "motivation_id": motivation.id,
        "scope": motivation.scope,
        "kind": motivation.kind,
        "title": motivation.title,
        "source_excerpt": motivation.source_excerpt,
    }
    return intent, reason, priority, metadata
