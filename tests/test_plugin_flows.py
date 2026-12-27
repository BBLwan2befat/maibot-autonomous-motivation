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
    async def get(self, key: str, default: Any = None) -> Any:
        if key == "bot.nickname":
            return "麦麦"
        if key == "personality.personality":
            return "好奇心强、温柔活泼"
        return default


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
    async def generate(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        del prompt, kwargs
        return {
            "success": True,
            "response": json.dumps(
                {
                    "create": [
                        {
                            "title": "打听耶加雪菲冲煮",
                            "content": "想问问他用的水温与粉水比",
                            "kind": "curiosity",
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
            matched_groups={"subcmd": f"done {secret_id}"},
        )
        assert ok_cross is False
        assert "私密生日惊喜" not in msg_cross

        ok_trigger_cross, msg_trigger_cross, _ = await plugin.handle_motivation_command(
            stream_id="g_coffee",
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

        # 5. 支持按列表序号操作 /motivation done 1
        ok_list, cmd_text, _ = await plugin.handle_motivation_command(
            stream_id="g_coffee",
            matched_groups={"subcmd": "list"},
        )
        assert ok_list is True
        assert "1." in cmd_text
        assert mid in cmd_text

        ok_done, done_text, _ = await plugin.handle_motivation_command(
            stream_id="g_coffee",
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
async def test_balanced_privacy_mode_and_cross_session_targeting(tmp_path: Path) -> None:
    plugin = AutonomousMotivationPlugin()
    cfg = AutonomousMotivationConfig()
    cfg.lifecycle.tick_interval_seconds = 3600
    plugin.set_plugin_config(cfg.model_dump(mode="python"))
    ctx = _FakeCtx(tmp_path / "data")
    noon_ts = datetime(2026, 12, 27, 14, 0, 0).timestamp()
    ctx.message.recent_by_chat["g_cabin"] = [
        {"id": "m_cabin_1", "timestamp": datetime.fromtimestamp(noon_ts - 25 * 60).isoformat()}
    ]
    plugin._set_context(ctx)  # type: ignore[arg-type]

    await plugin.on_load()
    try:
        # 1. 群聊列表隐藏私聊，私聊列表可见群聊
        group_listed = await plugin.tool_list_motivations(stream_id="g_coffee")
        assert "g_cabin" in {item["stream_id"] for item in group_listed["available_streams"]}
        assert "p_master" not in {item["stream_id"] for item in group_listed["available_streams"]}

        private_listed = await plugin.tool_list_motivations(stream_id="p_master")
        assert "g_cabin" in {item["stream_id"] for item in private_listed["available_streams"]}

        # 2. 平衡模式：私聊直接写全局池被阻止；群聊写全局池带 proactive_ready=True 返回 warning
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

        # 3. 模糊关键词返回候选，群聊指向私聊被拒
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

        # 4. 平衡模式：私聊仍可通过 target_stream 显式定向到允许的群聊并触发主动唤醒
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
    finally:
        await plugin.on_unload()
