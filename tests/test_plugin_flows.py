"""纯 SDK 层插件流程测试：工具、跨会话定向、平衡隐私边界、命令隔离、调度与 WebUI 后台任务。"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import json
import pytest

from maibot_sdk.context import PluginPaths

from plugins.autonomous_motivation.config import AutonomousMotivationConfig
from plugins.autonomous_motivation.plugin import AutonomousMotivationPlugin
from plugins.autonomous_motivation.scheduler import is_in_quiet_hours


class _FakeConfigCap:
    def __init__(self) -> None:
        self.values: Dict[str, Any] = {
            "bot.nickname": "麦麦",
            "personality.personality": "好奇心强、温柔活泼",
            "plugin.permission": ["qq:admin"],
            "plugin.command_permissions": {},
        }

    async def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


class _FakeSendCap:
    def __init__(self) -> None:
        self.sent: List[tuple[str, str]] = []

    async def text(self, text: str, stream_id: str) -> bool:
        self.sent.append((stream_id, text))
        return True


class _FakeProactiveCap:
    def __init__(self) -> None:
        self.triggers: List[Dict[str, Any]] = []

    async def trigger(self, stream_id: str, intent: str, **kwargs: Any) -> Dict[str, Any]:
        self.triggers.append({"stream_id": stream_id, "intent": intent, **kwargs})
        return {"success": True, "task_id": f"task_{len(self.triggers)}", "queued": True}


class _FakeMaisakaCap:
    def __init__(self) -> None:
        self.proactive = _FakeProactiveCap()


class _FakeChatCap:
    async def get_all_streams(self, platform: str = "all_platforms") -> List[Dict[str, Any]]:
        del platform
        return [
            {
                "session_id": "g_coffee",
                "group_name": "咖啡交流群",
                "is_group_session": True,
                "chat_type": "group",
                "platform": "qq",
            },
            {
                "session_id": "g_cabin",
                "group_name": "数据小兽小屋",
                "is_group_session": True,
                "chat_type": "group",
                "platform": "qq",
            },
            {
                "session_id": "g_cabin_2",
                "group_name": "海灵秘密小屋",
                "is_group_session": True,
                "chat_type": "group",
                "platform": "qq",
            },
            {
                "session_id": "p_master",
                "user_nickname": "主人",
                "is_group_session": False,
                "chat_type": "private",
                "platform": "qq",
            },
            {
                "session_id": "p_alice",
                "user_nickname": "爱丽丝",
                "is_group_session": False,
                "chat_type": "private",
                "platform": "qq",
            },
        ]


class _FakeMessageCap:
    def __init__(self) -> None:
        self.recent_by_chat: Dict[str, List[Dict[str, Any]]] = {}

    async def get_recent(self, chat_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        del limit
        if chat_id in self.recent_by_chat:
            return list(self.recent_by_chat[chat_id])
        return [{"id": "1"}, {"id": "2"}]

    async def build_readable(self, messages: Any, **kwargs: Any) -> str:
        del messages, kwargs
        return "群友: 今天喝了耶加雪菲，酸甜感绝了"


class _FakeLLMCap:
    def __init__(self) -> None:
        self.call_count = 0

    async def generate(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        del prompt, kwargs
        self.call_count += 1
        return {
            "success": True,
            "response": json.dumps(
                {
                    "create": [
                        {
                            "title": "打听耶加雪菲冲煮",
                            "content": "想问问他用的水温与粉水比",
                            "kind": "curiosity",
                            "source_excerpt": "今天喝了耶加雪菲，酸甜感绝了",
                            "intensity": 0.78,
                            "urgency": 0.65,
                            "proactive_ready": True,
                        }
                    ],
                    "reinforce": [],
                    "complete": [],
                    "global_candidates": [],
                },
                ensure_ascii=False,
            ),
        }


class _FakeLogger:
    def info(self, msg: str) -> None:
        del msg

    def warning(self, msg: str) -> None:
        del msg

    def error(self, msg: str, exc_info: bool = False) -> None:
        del msg, exc_info


class _FakeCtx:
    def __init__(self, data_dir: Path) -> None:
        self.paths = PluginPaths(data_dir=data_dir, runtime_dir=data_dir / "runtime")
        self.config = _FakeConfigCap()
        self.send = _FakeSendCap()
        self.maisaka = _FakeMaisakaCap()
        self.chat = _FakeChatCap()
        self.message = _FakeMessageCap()
        self.llm = _FakeLLMCap()
        self.logger = _FakeLogger()


def test_quiet_hours_wrap_around() -> None:
    assert is_in_quiet_hours(23, 23, 8) is True
    assert is_in_quiet_hours(3, 23, 8) is True
    assert is_in_quiet_hours(8, 23, 8) is False
    assert is_in_quiet_hours(14, 23, 8) is False
    assert is_in_quiet_hours(10, 9, 12) is True
    assert is_in_quiet_hours(12, 9, 12) is False
    assert is_in_quiet_hours(15, 8, 8) is False


@pytest.mark.asyncio
async def test_full_plugin_lifecycle_commands_isolation_and_webui_jobs(tmp_path: Path) -> None:
    plugin = AutonomousMotivationPlugin()
    cfg = AutonomousMotivationConfig()
    cfg.lifecycle.tick_interval_seconds = 3600
    plugin.set_plugin_config(cfg.model_dump(mode="python"))
    ctx = _FakeCtx(tmp_path / "data")
    plugin._set_context(ctx)  # type: ignore[arg-type]

    await plugin.on_load()
    try:
        noon_ts = datetime(2026, 12, 27, 14, 0, 0).timestamp()
        # 1. 记录群聊消息并创建局部动机
        await plugin.observe_incoming_message(
            message={
                "session_id": "g_coffee",
                "platform": "qq",
                "timestamp": datetime.fromtimestamp(noon_ts - 25 * 60).isoformat(),
                "is_command": False,
                "is_notify": False,
                "message_info": {
                    "group_info": {"group_id": "12345", "group_name": "咖啡交流群"},
                    "user_info": {"user_id": "u1", "user_nickname": "豆友"},
                },
            }
        )
        created_res = await plugin.tool_manage_motivation(
            action="create",
            stream_id="g_coffee",
            title="问手冲研磨度",
            content="想问问群友用的手摇磨豆机调多少格",
            kind="curiosity",
            intensity=0.80,
            urgency=0.65,
            proactive_ready=True,
        )
        assert created_res["success"] is True
        mid = created_res["motivation"]["id"]

        # 2. 创建私聊秘密动机，验证群聊命令绝不能越权操作或泄露标题
        secret_res = await plugin.tool_manage_motivation(
            action="create",
            stream_id="p_master",
            title="私密生日惊喜",
            content="别在群里说",
            kind="social_followup",
        )
        secret_id = secret_res["motivation"]["id"]

        ok_cross, msg_cross, _ = await plugin.handle_motivation_command(
            stream_id="g_coffee",
            platform="qq",
            user_id="admin",
            matched_groups={"subcmd": f"done {secret_id}"},
        )
        assert ok_cross is False
        assert "私密生日惊喜" not in msg_cross

        ok_trigger_cross, msg_trigger_cross, _ = await plugin.handle_motivation_command(
            stream_id="g_coffee",
            platform="qq",
            user_id="admin",
            matched_groups={"subcmd": f"trigger {secret_id}"},
        )
        assert ok_trigger_cross is False
        assert "私密生日惊喜" not in msg_trigger_cross

        # 3. 调度器在满足条件时触发主动唤醒；暂停后手动触发应被统一投递锁拒绝
        store = plugin._require_store()
        tick_res = await plugin._require_scheduler().run_tick(now=noon_ts)
        assert tick_res["proactive_triggered"] is not None
        assert ctx.maisaka.proactive.triggers[0]["stream_id"] == "g_coffee"

        await store.async_set_status(mid, "paused", actor="user")
        with pytest.raises(ValueError, match="活跃状态"):
            await plugin._require_scheduler().trigger_motivation(mid, actor="webui", manual=True)
        await store.async_set_status(mid, "active", actor="user")

        # 4. WebUI 暂停切换仅允许 active/paused
        await store.async_set_status(mid, "completed", actor="user")
        with pytest.raises(ValueError, match="已归档"):
            await plugin.webui_toggle_pause_motivation(mid)
        await store.async_set_status(mid, "active", actor="user")

        # 5. 支持按列表序号操作 /motivation done 1（仅限管理员 operator）
        ok_list, cmd_text, _ = await plugin.handle_motivation_command(
            stream_id="g_coffee",
            platform="qq",
            user_id="admin",
            matched_groups={"subcmd": "list"},
        )
        assert ok_list is True
        assert "1." in cmd_text
        assert mid in cmd_text

        ok_done, done_text, _ = await plugin.handle_motivation_command(
            stream_id="g_coffee",
            platform="qq",
            user_id="admin",
            matched_groups={"subcmd": "done 1"},
        )
        assert ok_done is True
        assert "问手冲研磨度" in done_text

        # 6. WebUI scan_now 必须立即返回后台任务状态（不阻塞 HTTP 超时）
        scan_res = await plugin.webui_scan_now()
        assert scan_res["started"] is True
        if plugin._webui_job_task is not None:
            await plugin._webui_job_task
        dashboard = await plugin.webui_dashboard()
        assert "扫描活跃会话完成" in dashboard["last_job_summary"]

        # 7. 热更新 reconcile 串行化启停
        await plugin._scheduler.reconcile(False)
        assert plugin._scheduler.is_running is False
        await plugin._scheduler.reconcile(True)
        assert plugin._scheduler.is_running is True
    finally:
        await plugin.on_unload()


@pytest.mark.asyncio
async def test_default_strict_isolation_and_opt_in_cross_session_targeting(tmp_path: Path) -> None:
    plugin = AutonomousMotivationPlugin()
    cfg = AutonomousMotivationConfig()
    cfg.lifecycle.tick_interval_seconds = 3600
    assert cfg.scope.allow_cross_session_targeting is False
    assert cfg.scope.allow_private_to_global is False
    plugin.set_plugin_config(cfg.model_dump(mode="python"))
    ctx = _FakeCtx(tmp_path / "data")
    noon_ts = datetime(2026, 12, 27, 14, 0, 0).timestamp()
    ctx.message.recent_by_chat["g_cabin"] = [
        {"id": "m_cabin_1", "timestamp": datetime.fromtimestamp(noon_ts - 25 * 60).isoformat()}
    ]
    plugin._set_context(ctx)  # type: ignore[arg-type]

    await plugin.on_load()
    try:
        # 1. 默认严格隔离：私聊 A 看不到私聊 B 也看不到群聊；群聊 A 看不到群聊 B 与私聊
        private_listed = await plugin.tool_list_motivations(stream_id="p_master")
        assert {item["stream_id"] for item in private_listed["available_streams"]} == {"p_master"}

        group_listed = await plugin.tool_list_motivations(stream_id="g_coffee")
        assert {item["stream_id"] for item in group_listed["available_streams"]} == {"g_coffee"}

        # 私聊 B 的既有动机：私聊 A 不能跨会话修改
        alice_mot = await plugin.tool_manage_motivation(
            action="create",
            stream_id="p_alice",
            title="爱丽丝的私聊秘密",
            content="仅限爱丽丝",
            kind="social_followup",
        )
        assert alice_mot["success"] is True
        alice_mid = alice_mot["motivation"]["id"]

        denied_p_to_p_create = await plugin.tool_manage_motivation(
            action="create",
            stream_id="p_master",
            target_stream="爱丽丝",
            title="越权注入私聊B",
            content="不应成功",
            proactive_ready=True,
        )
        assert denied_p_to_p_create["success"] is False
        assert "p_alice" not in json.dumps(denied_p_to_p_create, ensure_ascii=False)
        assert "爱丽丝的私聊" not in json.dumps(denied_p_to_p_create, ensure_ascii=False)

        denied_p_to_p_update = await plugin.tool_manage_motivation(
            action="update",
            stream_id="p_master",
            motivation_id=alice_mid,
            target_stream="p_alice",
            title="篡改",
        )
        assert denied_p_to_p_update["success"] is False

        # 默认关闭跨会话定向时，私聊 A 与群聊 A 也不能向其他群聊创建或修改局部动机
        denied_p_to_g = await plugin.tool_manage_motivation(
            action="create",
            stream_id="p_master",
            target_stream="数据小兽小屋",
            title="默认禁止跨群",
            content="不应成功",
            proactive_ready=True,
        )
        assert denied_p_to_g["success"] is False
        assert "g_cabin" not in json.dumps(denied_p_to_g, ensure_ascii=False)

        cabin_mot = await plugin.tool_manage_motivation(
            action="create",
            stream_id="g_cabin",
            title="小屋话题",
            content="小屋内局部动机",
        )
        cabin_mid = cabin_mot["motivation"]["id"]
        denied_g_to_g = await plugin.tool_manage_motivation(
            action="pause",
            stream_id="g_coffee",
            motivation_id=cabin_mid,
            target_stream="g_cabin",
        )
        assert denied_g_to_g["success"] is False

        # WebUI 管理员创建入口不受 LLM 工具跨会话限制影响（群聊与私聊均可创建）
        webui_group_res = await plugin.webui_create_motivation(
            scope="session",
            stream_name_query="数据小兽小屋",
            title="管理员建群聊动机",
            content="来自 WebUI",
            kind="curiosity",
            intensity_pct="70",
            urgency_pct="40",
            proactive_ready=False,
        )
        assert webui_group_res["created"] is True
        webui_priv_res = await plugin.webui_create_motivation(
            scope="session",
            stream_name_query="爱丽丝",
            title="管理员建私聊动机",
            content="来自 WebUI",
            kind="social_followup",
            intensity_pct="70",
            urgency_pct="40",
            proactive_ready=False,
        )
        assert webui_priv_res["created"] is True

        # 2. 平衡模式全局写入与修改校验：私聊不能创建或修改全局动机，群聊可以
        private_global_denied = await plugin.tool_manage_motivation(
            action="create",
            stream_id="p_master",
            scope="global",
            title="私聊想法",
            content="不该进全局",
            proactive_ready=True,
        )
        assert private_global_denied["success"] is False
        assert "allow_private_to_global" in private_global_denied["error"]

        group_global_warn = await plugin.tool_manage_motivation(
            action="create",
            stream_id="g_coffee",
            scope="global",
            title="喜欢收集头衔",
            content="觉得有个可爱头衔很开心",
            proactive_ready=True,
        )
        assert group_global_warn["success"] is True
        assert group_global_warn["motivation"]["proactive_ready"] is False
        assert "warning" in group_global_warn
        global_mid = group_global_warn["motivation"]["id"]

        for op in ("update", "complete", "pause", "resume", "dismiss"):
            res = await plugin.tool_manage_motivation(
                action=op,
                stream_id="p_master",
                motivation_id=global_mid,
                title="试图修改全局",
            )
            assert res["success"] is False, op
            assert "allow_private_to_global" in res["error"]

        # 3. 未知会话 fail-closed：不可识别为群聊，禁止创建或修改局部/全局动机
        assert await plugin._resolve_stream_info("unknown_xyz") == ("未知会话", "unknown")
        unknown_list = await plugin.tool_list_motivations(stream_id="unknown_xyz")
        assert unknown_list["session_motivations"] == []
        assert unknown_list["global_motivations"] == []
        assert unknown_list["available_streams"] == []
        assert (
            await plugin.tool_manage_motivation(
                action="create",
                stream_id="unknown_xyz",
                scope="session",
                title="未知会话局部",
                content="应被拒绝",
            )
        )["success"] is False
        assert (
            await plugin.tool_manage_motivation(
                action="create",
                stream_id="unknown_xyz",
                scope="global",
                title="未知会话全局",
                content="应被拒绝",
            )
        )["success"] is False
        assert (
            await plugin.tool_manage_motivation(
                action="dismiss",
                stream_id="unknown_xyz",
                motivation_id=global_mid,
            )
        )["success"] is False
        assert (
            await plugin.tool_manage_motivation(
                action="dismiss",
                stream_id="",
                motivation_id=alice_mid,
            )
        )["success"] is False
        assert (
            await plugin.tool_manage_motivation(
                action="dismiss",
                stream_id="",
                motivation_id=global_mid,
            )
        )["success"] is False

        # 4. 显式开启跨会话定向 + 白名单：即便把 p_alice 写进白名单，也严禁暴露/操作私聊 B
        cfg.scope.allow_cross_session_targeting = True
        cfg.scope.cross_session_target_stream_ids = ["g_cabin", "p_alice"]
        plugin.set_plugin_config(cfg.model_dump(mode="python"))

        whitelisted_listed = await plugin.tool_list_motivations(stream_id="p_master")
        assert {item["stream_id"] for item in whitelisted_listed["available_streams"]} == {"p_master", "g_cabin"}

        still_denied_p_to_p = await plugin.tool_manage_motivation(
            action="create",
            stream_id="p_master",
            target_stream="p_alice",
            title="仍然禁止私聊B",
            content="绝不放行",
        )
        assert still_denied_p_to_p["success"] is False

        non_whitelisted_group = await plugin.tool_manage_motivation(
            action="create",
            stream_id="p_master",
            target_stream="海灵秘密小屋",
            title="不在白名单的群",
            content="应被拒绝",
        )
        assert non_whitelisted_group["success"] is False

        targeted_res = await plugin.tool_manage_motivation(
            action="create",
            stream_id="p_master",
            scope="global",
            target_stream="数据小兽小屋",
            title="找烬炎要头衔",
            content="去数据小兽小屋喊烬炎要「接住数据小兽」头衔",
            kind="playful_impulse",
            intensity=0.82,
            urgency=0.68,
            proactive_ready=True,
        )
        assert targeted_res["success"] is True
        assert targeted_res["motivation"]["scope"] == "session"
        assert targeted_res["motivation"]["stream_id"] == "g_cabin"
        assert targeted_res["motivation"]["proactive_ready"] is True
        assert "note" in targeted_res

        tick_res = await plugin._require_scheduler().run_tick(now=noon_ts)
        assert tick_res["proactive_triggered"] is not None
        assert tick_res["proactive_triggered"]["stream_name"] == "数据小兽小屋"
        assert ctx.maisaka.proactive.triggers[0]["stream_id"] == "g_cabin"

        # 5. 清空跨群白名单后，模糊关键词返回候选，但仍禁止群聊指向私聊
        cfg.scope.cross_session_target_stream_ids = []
        plugin.set_plugin_config(cfg.model_dump(mode="python"))

        ambiguous_res = await plugin.tool_manage_motivation(
            action="create",
            stream_id="p_master",
            target_stream="小屋",
            title="找烬炎要头衔",
            content="去小屋问问能不能挂头衔",
            proactive_ready=True,
        )
        assert ambiguous_res["success"] is False
        assert len(ambiguous_res["candidates"]) == 2

        denied_group_to_private = await plugin.tool_manage_motivation(
            action="create",
            stream_id="g_coffee",
            target_stream="主人",
            title="越权",
            content="不行",
        )
        assert denied_group_to_private["success"] is False
    finally:
        await plugin.on_unload()


@pytest.mark.asyncio
async def test_non_operator_command_rejection_and_proactive_disabled_guard(tmp_path: Path) -> None:
    plugin = AutonomousMotivationPlugin()
    cfg = AutonomousMotivationConfig()
    cfg.lifecycle.tick_interval_seconds = 3600
    plugin.set_plugin_config(cfg.model_dump(mode="python"))
    ctx = _FakeCtx(tmp_path / "data")
    plugin._set_context(ctx)  # type: ignore[arg-type]

    await plugin.on_load()
    try:
        global_res = await plugin.tool_manage_motivation(
            action="create",
            stream_id="g_coffee",
            scope="global",
            title="全局兴趣保护测试",
            content="不应被普通用户修改",
        )
        global_id = global_res["motivation"]["id"]

        session_res = await plugin.tool_manage_motivation(
            action="create",
            stream_id="g_coffee",
            scope="session",
            title="群聊动机测试",
            content="不应被普通用户触发",
            intensity=0.90,
            urgency=0.80,
            proactive_ready=True,
        )
        session_mid = session_res["motivation"]["id"]

        # 普通用户调用所有敏感子命令均应被拒绝，且不得修改状态、不得触发唤醒或 LLM
        for subcmd in (
            "list",
            f"done {global_id}",
            f"pause {global_id}",
            f"ignore {global_id}",
            f"trigger {session_mid}",
            "generate",
        ):
            ok, reply, intercept = await plugin.handle_motivation_command(
                stream_id="g_coffee",
                platform="qq",
                user_id="normal_user",
                is_local_operator=False,
                matched_groups={"subcmd": subcmd},
            )
            assert ok is False, subcmd
            assert intercept is True, subcmd
            assert "权限" in reply, subcmd

        # 插件代投递消息即使伪装为管理员也必须被拒绝
        ok_relay, _, _ = await plugin.handle_motivation_command(
            stream_id="g_coffee",
            platform="qq",
            user_id="admin",
            is_local_operator=False,
            message={
                "platform": "qq",
                "message_info": {
                    "user_info": {"user_id": "admin"},
                    "additional_config": {"relayed_by_plugin": "pet"},
                },
            },
            matched_groups={"subcmd": f"ignore {global_id}"},
        )
        assert ok_relay is False

        store = plugin._require_store()
        global_after = await store.async_get_motivation(global_id)
        assert global_after is not None and global_after.status == "active"
        assert ctx.maisaka.proactive.triggers == []
        assert ctx.llm.call_count == 0

        # proactive.enabled=False 时，manual=True 也必须拒绝投递
        cfg.proactive.enabled = False
        plugin.set_plugin_config(cfg.model_dump(mode="python"))
        with pytest.raises(ValueError, match="未启用"):
            await plugin._require_scheduler().trigger_motivation(session_mid, actor="command", manual=True)
        assert ctx.maisaka.proactive.triggers == []

        # 本地操作员不受 qq:admin 列表限制，可以正常执行
        ok_local, local_text, _ = await plugin.handle_motivation_command(
            stream_id="g_coffee",
            is_local_operator=True,
            matched_groups={"subcmd": "list"},
        )
        assert ok_local is True
        assert global_id in local_text
    finally:
        await plugin.on_unload()


@pytest.mark.asyncio
async def test_dormant_recall_end_to_end_injection_dedup(tmp_path: Path) -> None:
    plugin = AutonomousMotivationPlugin()
    cfg = AutonomousMotivationConfig()
    cfg.lifecycle.tick_interval_seconds = 3600
    plugin.set_plugin_config(cfg.model_dump(mode="python"))
    ctx = _FakeCtx(tmp_path / "data")
    plugin._set_context(ctx)  # type: ignore[arg-type]

    await plugin.on_load()
    try:
        store = plugin._require_store()
        dormant = await store.async_create(
            scope="session",
            stream_id="g_coffee",
            stream_name="咖啡交流群",
            chat_type="group",
            title="手摇磨豆机刻度",
            content="想问问大家手摇磨豆机调多少格适合手冲",
            source_excerpt="手摇磨豆机调多少格",
            intensity=0.60,
            urgency=0.50,
            proactive_ready=True,
        )
        await store.async_set_status(dormant.id, "expired", actor="scheduler")

        # 收到提及关键词的新消息 -> 自动唤醒沉睡动机并标记为最近忽然想起
        await plugin.observe_incoming_message(
            message={
                "session_id": "g_coffee",
                "platform": "qq",
                "processed_plain_text": "刚入手了手摇磨豆机，不知道刻度该调多少",
                "is_command": False,
                "is_notify": False,
                "message_info": {
                    "group_info": {"group_id": "12345", "group_name": "咖啡交流群"},
                    "user_info": {"user_id": "u1", "user_nickname": "豆友"},
                },
            }
        )
        refreshed = await store.async_get_motivation(dormant.id)
        assert refreshed is not None
        assert refreshed.status == "active"
        assert refreshed.proactive_ready is False

        # Planner 注入应将其放在“忽然想起”小节，且不会在“当前聊天里惦记的事”重复出现
        planner_res = await plugin.inject_motivations_to_planner(
            items=[
                {
                    "item_type": "UserMessageItem",
                    "meta": {"item_id": "u_tail", "logical_turn_id": None, "timestamp": "2026-12-29T13:30:00"},
                    "parts": [{"type": "text", "text": "刚入手了手摇磨豆机，不知道刻度该调多少"}],
                }
            ],
            session_id="g_coffee",
        )
        injected_items = planner_res["modified_kwargs"]["items"]
        assert len(injected_items) == 2
        planner_text = injected_items[1]["parts"][0]["text"]
        assert "忽然想起" in planner_text
        assert "手摇磨豆机刻度" in planner_text
        assert "当前聊天里惦记的事：" not in planner_text

        # Replyer 注入应同样使用“忽然想起”提示且不重复
        replyer_res = await plugin.inject_motivations_to_replyer(
            session_id="g_coffee",
            extra_prompt="",
            match_text="刚入手了手摇磨豆机，不知道刻度该调多少",
        )
        replyer_hint = replyer_res["modified_kwargs"]["extra_prompt"]
        assert "忽然想起：手摇磨豆机刻度" in replyer_hint
        assert "你在这个聊天里还惦记着：" not in replyer_hint
    finally:
        await plugin.on_unload()
