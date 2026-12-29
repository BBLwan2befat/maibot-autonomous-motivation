"""宿主契约测试：验证真实 ManifestValidator、WebUI Schema v2 及 Planner 上下文协议。"""

from datetime import datetime
from pathlib import Path

from src.llm_models.payload_content.context_item import (
    CONTEXT_ITEM_SCHEMA_VERSION,
    ContextItemMeta,
    ContextTextPart,
    UserMessageItem,
)
from src.llm_models.payload_content.context_protocol import ContextProtocolMode
from src.plugin_runtime.component_query import ComponentQueryService
from src.plugin_runtime.host.component_registry import ComponentRegistry
from src.plugin_runtime.hook_payloads import deserialize_prompt_items, serialize_prompt_items
from src.plugin_runtime.runner.manifest_validator import ManifestValidator
from src.plugin_runtime.webui_schema import load_webui_extension

from plugins.autonomous_motivation.models import Motivation
from plugins.autonomous_motivation.plugin import PLUGIN_ID, AutonomousMotivationPlugin
from plugins.autonomous_motivation.prompt_builder import (
    build_planner_motivation_block,
    inject_motivation_into_planner_items,
)

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def test_real_manifest_loader_and_webui_schema_v2() -> None:
    validator = ManifestValidator(log_errors=False)
    manifest = validator.load_from_plugin_path(PLUGIN_ROOT)
    assert manifest is not None, validator.errors
    assert manifest.id == "github.bblwan2befat.autonomous-motivation"
    assert manifest.version == "1.1.0"
    assert manifest.license == "GPL-3.0-or-later"
    assert (PLUGIN_ROOT / "LICENSE").is_file()
    assert manifest.capabilities == [
        "llm.generate",
        "chat.get_all_streams",
        "message.get_recent",
        "message.build_readable",
        "maisaka.proactive.trigger",
        "send.text",
        "config.get",
    ]

    extension = load_webui_extension(str(PLUGIN_ROOT))
    assert extension is not None
    assert extension.schema_version == 2
    assert {page.id for page in extension.pages} == {"dashboard", "manage"}


def test_planner_injection_preserves_original_items_and_is_deterministic() -> None:
    original_tail = UserMessageItem(
        meta=ContextItemMeta(item_id="tail_1", logical_turn_id=None, timestamp=datetime(2026, 12, 27, 16, 0, 0)),
        parts=(ContextTextPart("现在是 16:00，请决策下一步。"),),
    )
    serialized = serialize_prompt_items([original_tail])
    sample_motivation = Motivation(
        id="m1",
        scope="session",
        stream_id="g_coffee",
        stream_name="咖啡交流群",
        chat_type="group",
        title="问研磨度",
        content="想知道手摇磨豆机调多少格",
        kind="curiosity",
        trigger_hint="聊到咖啡时",
        source_excerpt="",
        intensity=0.72,
        urgency=0.50,
        proactive_ready=False,
        status="active",
        proactive_count=0,
        mention_count=1,
        created_at=1000.0,
        updated_at=1000.0,
        last_reinforced_at=1000.0,
        last_proactive_at=0.0,
        expires_at=0.0,
    )
    block = build_planner_motivation_block([sample_motivation], [], stream_name="咖啡交流群")
    assert "%" not in block
    assert "挺在意" in block
    assert "问研磨度" in block

    injected_1 = inject_motivation_into_planner_items(serialized, block)
    injected_2 = inject_motivation_into_planner_items(serialized, block)
    assert injected_1 == injected_2

    restored = deserialize_prompt_items(
        injected_1,
        item_schema_version=CONTEXT_ITEM_SCHEMA_VERSION,
        mode=ContextProtocolMode.REQUEST_CONTEXT,
        original_items=[original_tail],
    )
    assert len(restored) == 2
    # 原有尾部 Item 必须完全未被改动，保留原始对象引用与内容
    assert restored[0] is original_tail
    assert restored[1].meta.item_id.startswith("autonomous_motivation:")
    assert "<autonomous_motivations>" in "".join(p.text for p in restored[1].parts)  # type: ignore[union-attr]


def test_motivation_command_registers_operator_permission() -> None:
    info = getattr(AutonomousMotivationPlugin.handle_motivation_command, "__maibot_component_info__", None)
    assert info is not None
    assert info.name == "motivation"
    assert info.metadata.get("permission") == "operator"

    registry = ComponentRegistry()
    metadata = dict(info.metadata)
    metadata["description"] = info.description
    metadata["command_pattern"] = info.command_pattern
    metadata["aliases"] = list(info.aliases)
    registry.register_component("motivation", "COMMAND", PLUGIN_ID, metadata)

    match = registry.find_command_by_text("/motivation list")
    assert match is not None
    entry, _ = match
    command_info = ComponentQueryService._build_command_info(entry)
    assert command_info.permission == "operator"


def test_planner_recalled_section_preserves_original_tail_and_dedups() -> None:
    original_tail = UserMessageItem(
        meta=ContextItemMeta(item_id="tail_2", logical_turn_id=None, timestamp=datetime(2026, 12, 29, 13, 30, 0)),
        parts=(ContextTextPart("刚聊到露营，请决策下一步。"),),
    )
    serialized = serialize_prompt_items([original_tail])
    recalled = Motivation(
        id="m_old",
        scope="session",
        stream_id="g_camp",
        stream_name="户外群",
        chat_type="group",
        title="露营天幕清单",
        content="以前惦记着问大家天幕怎么选",
        kind="curiosity",
        trigger_hint="聊到露营时",
        source_excerpt="去湖边露营要带天幕",
        intensity=0.48,
        urgency=0.30,
        proactive_ready=False,
        status="active",
        proactive_count=0,
        mention_count=2,
        created_at=1000.0,
        updated_at=2000.0,
        last_reinforced_at=2000.0,
        last_proactive_at=0.0,
        expires_at=90000.0,
        last_decayed_at=2000.0,
        last_recalled_at=2000.0,
    )
    block = build_planner_motivation_block(
        [recalled],
        [],
        recalled_motivations=[recalled],
        stream_name="户外群",
    )
    assert "忽然想起" in block
    assert "当前聊天里惦记的事：" not in block
    assert block.count("露营天幕清单") == 1

    injected = inject_motivation_into_planner_items(serialized, block)
    restored = deserialize_prompt_items(
        injected,
        item_schema_version=CONTEXT_ITEM_SCHEMA_VERSION,
        mode=ContextProtocolMode.REQUEST_CONTEXT,
        original_items=[original_tail],
    )
    assert restored[0] is original_tail
    assert restored[1].meta.item_id.startswith("autonomous_motivation:")
