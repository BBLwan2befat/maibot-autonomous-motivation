"""MotivationExtractor 提炼、隐私边界、原子水位、JSON 健壮性与全局归纳测试。"""

from pathlib import Path
from typing import Any, Dict, List

import json
import pytest

from plugins.autonomous_motivation.config import AutonomousMotivationConfig
from plugins.autonomous_motivation.extractor import (
    MotivationExtractor,
    parse_llm_json_object,
    verify_source_excerpt,
)
from plugins.autonomous_motivation.store import MotivationStore


class _FakeMessageCap:
    def __init__(self, messages: Any, readable: Any) -> None:
        self._messages = messages
        self._readable = readable

    async def get_recent(self, chat_id: str, limit: int = 10) -> Any:
        del chat_id, limit
        return self._messages

    async def build_readable(self, messages: Any, **kwargs: Any) -> Any:
        del messages, kwargs
        return self._readable


class _FakeLLMCap:
    def __init__(self, responses: List[Dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.prompts: List[str] = []

    async def generate(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        del kwargs
        self.prompts.append(prompt)
        return self._responses.pop(0)


class _FakeLogger:
    def info(self, msg: str) -> None:
        del msg

    def warning(self, msg: str) -> None:
        del msg

    def error(self, msg: str, exc_info: bool = False) -> None:
        del msg, exc_info


class _FakeCtx:
    def __init__(self, message_cap: _FakeMessageCap, llm_cap: _FakeLLMCap) -> None:
        self.message = message_cap
        self.llm = llm_cap
        self.logger = _FakeLogger()


def test_parse_llm_json_object_robust() -> None:
    raw_fenced = "```json\n{\"create\": [], \"reinforce\": [], \"complete\": [], \"global_candidates\": []}\n```"
    assert parse_llm_json_object(raw_fenced) == {
        "create": [],
        "reinforce": [],
        "complete": [],
        "global_candidates": [],
    }
    raw_think_and_trailing = (
        "<think>先分析一下群聊内容...</think>\n"
        '{"create": [], "reinforce": [], "complete": [], "global_candidates": []}\n'
        "以上为结果说明。"
    )
    assert parse_llm_json_object(raw_think_and_trailing)["create"] == []

    with pytest.raises(ValueError):
        parse_llm_json_object("这里没有任何 JSON")


@pytest.mark.asyncio
async def test_sdk_error_dict_does_not_clear_pending_watermark(tmp_path: Path) -> None:
    cfg = AutonomousMotivationConfig()
    store = MotivationStore(tmp_path / "motivations.db")
    await store.async_init()
    try:
        for _ in range(3):
            await store.async_record_incoming_message(
                stream_id="g_err",
                stream_name="异常测试群",
                chat_type="group",
                platform="qq",
            )
        ctx = _FakeCtx(
            message_cap=_FakeMessageCap({"success": False, "error": "db timeout"}, ""),
            llm_cap=_FakeLLMCap([]),
        )
        extractor = MotivationExtractor(
            ctx=ctx,  # type: ignore[arg-type]
            store=store,
            get_config=lambda: cfg,
            get_persona=lambda: ("麦麦", "活泼好奇"),
        )
        outcome = await extractor.extract_for_session(
            stream_id="g_err",
            stream_name="异常测试群",
            chat_type="group",
            force=True,
        )
        assert "读取近期消息失败" in outcome.skipped_reason
        activity = await store.async_get_session_activity("g_err")
        assert activity is not None
        assert activity.pending_message_count == 3
    finally:
        await store.async_close()


@pytest.mark.asyncio
async def test_private_chat_blocks_global_candidates_and_string_bool(tmp_path: Path) -> None:
    cfg = AutonomousMotivationConfig()
    assert cfg.scope.allow_private_to_global is False

    store = MotivationStore(tmp_path / "motivations.db")
    await store.async_init()
    try:
        llm_payload = {
            "create": [
                {
                    "title": "关心小明面试",
                    "content": "小明明天有技术面试，过几天想问问结果",
                    "kind": "social_followup",
                    "trigger_hint": "聊天冷场或第二天",
                    "source_excerpt": "我明天就要面试了",
                    "intensity": 0.78,
                    "urgency": 0.62,
                    "proactive_ready": "false",
                }
            ],
            "reinforce": [],
            "complete": [],
            "global_candidates": [
                {
                    "title": "不应泄露的全局兴趣",
                    "content": "来自私聊的敏感内容",
                    "kind": "personal_goal",
                    "intensity": 0.8,
                }
            ],
        }
        ctx = _FakeCtx(
            message_cap=_FakeMessageCap([{"id": "1"}, {"id": "2"}], "小明: 我明天就要面试了\n麦麦: 加油呀！"),
            llm_cap=_FakeLLMCap([{"success": True, "response": json.dumps(llm_payload, ensure_ascii=False)}]),
        )
        extractor = MotivationExtractor(
            ctx=ctx,  # type: ignore[arg-type]
            store=store,
            get_config=lambda: cfg,
            get_persona=lambda: ("麦麦", "活泼好奇"),
        )
        outcome = await extractor.extract_for_session(
            stream_id="private_xiaoming",
            stream_name="小明的私聊",
            chat_type="private",
            force=True,
        )
        assert len(outcome.created) == 1
        assert outcome.global_created == []
        created = await store.async_get_motivation(outcome.created[0])
        assert created is not None
        assert created.proactive_ready is False
        globals_list = await store.async_list_motivations(scope="global", statuses=("active",))
        assert globals_list == []

        # 全局归纳时也必须过滤掉私聊动机
        syn_outcome = await extractor.synthesize_global_interests(force=True)
        assert syn_outcome.skipped_reason == "没有可用于归纳的近期局部动机素材"
    finally:
        await store.async_close()


@pytest.mark.asyncio
async def test_group_extraction_dedups_and_handles_dirty_float(tmp_path: Path) -> None:
    cfg = AutonomousMotivationConfig()
    store = MotivationStore(tmp_path / "motivations.db")
    await store.async_init()
    try:
        first_resp = {
            "create": [
                {
                    "title": "追问新番观后感",
                    "content": "群友推荐了一部科幻番，想看完回来聊聊",
                    "kind": "curiosity",
                    "source_excerpt": "这部科幻番超棒",
                    "intensity": 0.60,
                    "urgency": 0.40,
                    "proactive_ready": False,
                }
            ],
            "reinforce": [],
            "complete": [],
            "global_candidates": [
                {
                    "title": "探索科幻作品",
                    "content": "最近对硬科幻题材产生了兴趣",
                    "kind": "personal_goal",
                    "intensity": 0.62,
                }
            ],
        }
        # 在 reinforce 中故意传入非法字符串 "0.1~0.2"，验证不会崩溃或部分提交
        second_resp = {
            "create": [
                {
                    "title": "追问新番观后感",
                    "content": "还是挺想聊聊大家推荐的那部科幻番",
                    "kind": "curiosity",
                    "source_excerpt": "这部科幻番超棒",
                    "intensity": 0.65,
                    "urgency": 0.55,
                    "proactive_ready": True,
                }
            ],
            "reinforce": [],
            "complete": [],
            "global_candidates": [],
        }
        ctx = _FakeCtx(
            message_cap=_FakeMessageCap([{"id": "1"}, {"id": "2"}], "群友A: 这部科幻番超棒"),
            llm_cap=_FakeLLMCap(
                [
                    {"success": True, "response": json.dumps(first_resp, ensure_ascii=False)},
                    {"success": True, "response": json.dumps(second_resp, ensure_ascii=False)},
                ]
            ),
        )
        extractor = MotivationExtractor(
            ctx=ctx,  # type: ignore[arg-type]
            store=store,
            get_config=lambda: cfg,
            get_persona=lambda: ("麦麦", "活泼好奇"),
        )
        o1 = await extractor.extract_for_session(
            stream_id="group_1",
            stream_name="科幻吹水群",
            chat_type="group",
            force=True,
        )
        assert len(o1.created) == 1
        assert len(o1.global_created) == 1

        bad_reinforce = {
            "create": [],
            "reinforce": [{"id": o1.created[0], "intensity_delta": "0.1~0.2", "urgency_delta": "bad", "note": "再提"}],
            "complete": [],
            "global_candidates": [],
        }
        ctx.llm._responses.insert(0, {"success": True, "response": json.dumps(bad_reinforce, ensure_ascii=False)})
        o_dirty = await extractor.extract_for_session(
            stream_id="group_1",
            stream_name="科幻吹水群",
            chat_type="group",
            force=True,
        )
        assert o_dirty.reinforced == [o1.created[0]]

        o2 = await extractor.extract_for_session(
            stream_id="group_1",
            stream_name="科幻吹水群",
            chat_type="group",
            force=True,
        )
        assert o2.created == []
        assert len(o2.reinforced) == 1
        items = await store.async_list_motivations(scope="session", stream_id="group_1", statuses=("active",))
        assert len(items) == 1
        assert items[0].mention_count == 3
        assert items[0].proactive_ready is True
    finally:
        await store.async_close()


@pytest.mark.asyncio
async def test_global_synthesis_excludes_stale_completed_items(tmp_path: Path) -> None:
    cfg = AutonomousMotivationConfig()
    store = MotivationStore(tmp_path / "motivations.db")
    await store.async_init()
    try:
        stale = await store.async_create(
            scope="session",
            stream_id="g1",
            stream_name="老群",
            chat_type="group",
            title="十天前的旧事",
            content="很久之前的一次性任务",
            now=1000.0,
        )
        await store.async_set_status(stale.id, "completed", actor="bot", now=1001.0)
        ctx = _FakeCtx(message_cap=_FakeMessageCap([], ""), llm_cap=_FakeLLMCap([]))
        extractor = MotivationExtractor(
            ctx=ctx,  # type: ignore[arg-type]
            store=store,
            get_config=lambda: cfg,
            get_persona=lambda: ("麦麦", "活泼好奇"),
        )
        outcome = await extractor.synthesize_global_interests(force=True)
        assert outcome.skipped_reason == "没有可用于归纳的近期局部动机素材"
    finally:
        await store.async_close()


@pytest.mark.asyncio
async def test_extraction_enforces_cooldown_and_rejects_unknown_chat_type(tmp_path: Path) -> None:
    cfg = AutonomousMotivationConfig()
    cfg.extraction.min_extract_interval_seconds = 600
    store = MotivationStore(tmp_path / "motivations.db")
    await store.async_init()
    try:
        llm_cap = _FakeLLMCap(
            [
                {
                    "success": True,
                    "response": json.dumps(
                        {"create": [], "reinforce": [], "complete": [], "global_candidates": []},
                        ensure_ascii=False,
                    ),
                }
            ]
        )
        ctx = _FakeCtx(
            message_cap=_FakeMessageCap([{"id": "1"}, {"id": "2"}], "群友: 随便聊聊"),
            llm_cap=llm_cap,
        )
        extractor = MotivationExtractor(
            ctx=ctx,  # type: ignore[arg-type]
            store=store,
            get_config=lambda: cfg,
            get_persona=lambda: ("麦麦", "活泼好奇"),
        )

        # 未知会话类型必须 fail-closed 拒绝提炼
        unknown_outcome = await extractor.extract_for_session(
            stream_id="unknown_stream",
            stream_name="未知会话",
            chat_type="unknown",
            force=True,
        )
        assert unknown_outcome.skipped_reason == "无法识别会话类型"
        assert len(llm_cap.prompts) == 0

        # 首次提炼记录 last_extracted_at 后，非强制调用必须在冷却期内跳过
        await store.async_record_incoming_message(
            stream_id="group_cool",
            stream_name="冷却测试群",
            chat_type="group",
            platform="qq",
        )
        first = await extractor.extract_for_session(
            stream_id="group_cool",
            stream_name="冷却测试群",
            chat_type="group",
            force=False,
        )
        assert first.skipped_reason == ""
        assert len(llm_cap.prompts) == 1

        second = await extractor.extract_for_session(
            stream_id="group_cool",
            stream_name="冷却测试群",
            chat_type="group",
            force=False,
        )
        assert second.skipped_reason == "提炼冷却中"
        assert len(llm_cap.prompts) == 1
    finally:
        await store.async_close()


def test_verify_source_excerpt_grounding_rules() -> None:
    chat_log = (
        "[14:02] 小明：我下周准备去杭州参加漫展啦，好期待！\n"
        "[14:03] 阿红: 这家店的浅烘耶加雪菲味道真的很绝\n"
        "[14:05] 小白: 刚才系统提示 200 OK"
    )
    # 精确匹配、去引号、省略号分段、长句轻微误差容错
    assert verify_source_excerpt("去杭州参加漫展", chat_log) is True
    assert verify_source_excerpt("「浅烘耶加雪菲味道真的很绝」", chat_log) is True
    assert verify_source_excerpt("准备去杭州...好期待", chat_log) is True
    assert verify_source_excerpt("这家店的浅烘耶加雪菲味道真绝", chat_log) is True

    # 拒绝空串、过短、仅发言人名/时间戳、脑补文案
    assert verify_source_excerpt("", chat_log) is False
    assert verify_source_excerpt("杭州", chat_log) is False
    assert verify_source_excerpt("14:02 小明", chat_log) is False
    assert verify_source_excerpt("小明：", chat_log) is False
    assert verify_source_excerpt("他今天看起来心情很不好其实压力很大", chat_log) is False
    assert verify_source_excerpt("去...好", chat_log) is False


@pytest.mark.asyncio
async def test_extractor_rejects_ungrounded_create_and_respects_toggle(tmp_path: Path) -> None:
    cfg = AutonomousMotivationConfig()
    store = MotivationStore(tmp_path / "motivations.db")
    await store.async_init()
    try:
        payload = {
            "create": [
                {
                    "title": "脑补的担心",
                    "content": "感觉他最近一定特别焦虑",
                    "kind": "social_followup",
                    "source_excerpt": "他没说出口其实一直很难过",
                    "intensity": 0.65,
                    "urgency": 0.40,
                    "proactive_ready": False,
                }
            ],
            "reinforce": [],
            "complete": [],
            "global_candidates": [
                {
                    "title": "关注手冲咖啡",
                    "content": "最近对不同烘焙度的咖啡风味挺好奇",
                    "kind": "personal_goal",
                    "intensity": 0.58,
                }
            ],
        }
        ctx = _FakeCtx(
            message_cap=_FakeMessageCap(
                [{"id": "1"}, {"id": "2"}],
                "[12:00] 小豆: 今天试了中烘埃塞俄比亚手冲，花香挺明显",
            ),
            llm_cap=_FakeLLMCap(
                [
                    {"success": True, "response": json.dumps(payload, ensure_ascii=False)},
                    {"success": True, "response": json.dumps(payload, ensure_ascii=False)},
                ]
            ),
        )
        extractor = MotivationExtractor(
            ctx=ctx,  # type: ignore[arg-type]
            store=store,
            get_config=lambda: cfg,
            get_persona=lambda: ("麦麦", "活泼好奇"),
        )
        # 默认开启 require_source_grounding：丢弃脑补 create，保留 global_candidates
        o1 = await extractor.extract_for_session(
            stream_id="g_ground",
            stream_name="咖啡群",
            chat_type="group",
            force=True,
        )
        assert o1.created == []
        assert o1.rejected_ungrounded == 1
        assert len(o1.global_created) == 1
        assert "不可替对方脑补" in ctx.llm.prompts[0]

        # 关闭开关后允许通过
        cfg.extraction.require_source_grounding = False
        o2 = await extractor.extract_for_session(
            stream_id="g_ground",
            stream_name="咖啡群",
            chat_type="group",
            force=True,
        )
        assert len(o2.created) == 1
        assert o2.rejected_ungrounded == 0
    finally:
        await store.async_close()
