"""MotivationStore 持久化、无锁快照、终态关闭、独立衰减、容量与 SQL 过滤测试。"""

from pathlib import Path

import pytest
import sqlite3

from plugins.autonomous_motivation.models import GLOBAL_STREAM_ID, GLOBAL_STREAM_NAME, clamp_unit, parse_bool_strict
from plugins.autonomous_motivation.store import MotivationStore, compute_similarity


def test_value_helpers_strict() -> None:
    assert clamp_unit(float("nan"), 0.5) == 0.5
    assert clamp_unit(float("inf"), 0.5) == 0.5
    assert clamp_unit(True, 0.5) == 0.5
    assert clamp_unit(1.8) == 1.0
    assert clamp_unit(-0.2) == 0.0
    assert parse_bool_strict("false", True) is False
    assert parse_bool_strict("TRUE", False) is True
    assert parse_bool_strict(False, True) is False
    assert parse_bool_strict("unknown", True) is True


@pytest.mark.asyncio
async def test_store_crud_and_lockfree_snapshot(tmp_path: Path) -> None:
    store = MotivationStore(tmp_path / "motivations.db")
    await store.async_init()
    try:
        m1 = await store.async_create(
            scope="session",
            stream_id="s_group_1",
            stream_name="测试群",
            chat_type="group",
            title="追问露营计划",
            content="想问问大家这周末去哪露营",
            kind="curiosity",
            intensity=0.72,
            urgency=0.55,
            proactive_ready=True,
            max_active=5,
        )
        m_global = await store.async_create(
            scope="global",
            stream_id=GLOBAL_STREAM_ID,
            stream_name=GLOBAL_STREAM_NAME,
            chat_type="global",
            title="学习咖啡手冲",
            content="最近对浅烘手冲很有兴趣",
            kind="personal_goal",
            intensity=0.60,
            urgency=0.20,
            max_active=5,
        )

        # 无锁快照严格隔离其他会话的局部动机
        session_items, global_items = store.get_cached_active_for_session("s_group_1", min_intensity=0.25)
        assert [item.id for item in session_items] == [m1.id]
        assert [item.id for item in global_items] == [m_global.id]

        other_session_items, other_global_items = store.get_cached_active_for_session("s_group_2", min_intensity=0.25)
        assert other_session_items == []
        assert [item.id for item in other_global_items] == [m_global.id]

        # 精确 SQL COUNT 汇总
        summary = await store.async_count_summary()
        assert summary["active_session"] == 1
        assert summary["active_global"] == 1

        # 强化并验证强度提升与次数累加
        reinforced = await store.async_reinforce(m1.id, intensity_delta=0.15, urgency_delta=0.10, note="群里又提到")
        assert reinforced is not None
        assert reinforced.mention_count == 2
        assert reinforced.intensity == pytest.approx(0.87, abs=0.001)

        # 暂停后应从活跃缓存移除，且自动强化不应擅自恢复暂停项
        await store.async_set_status(m1.id, "paused", actor="user")
        paused_cache, _ = store.get_cached_active_for_session("s_group_1", min_intensity=0.1)
        assert paused_cache == []
        assert await store.async_reinforce(m1.id, intensity_delta=0.1) is None

        # 恢复并标记完成
        await store.async_set_status(m1.id, "active", actor="user")
        await store.async_set_status(m1.id, "completed", actor="bot")
        removed = await store.async_purge_archived(actor="test")
        assert removed == 1
        assert await store.async_get_motivation(m1.id) is None
    finally:
        await store.async_close()

    # 终态关闭后必须拒绝后续数据库操作
    with pytest.raises(RuntimeError, match="已关闭"):
        await store.async_count_summary()


@pytest.mark.asyncio
async def test_store_similarity_and_capacity(tmp_path: Path) -> None:
    store = MotivationStore(tmp_path / "motivations.db")
    await store.async_init()
    try:
        assert compute_similarity("周末露营计划", "想问大家去哪", "周末露营计划", "想看看装备") == 1.0

        await store.async_create(
            scope="session",
            stream_id="s1",
            stream_name="群A",
            chat_type="group",
            title="问周末露营地点",
            content="大家还没说周六去哪个营地",
            intensity=0.40,
            max_active=2,
            now=1000.0,
        )
        m_high = await store.async_create(
            scope="session",
            stream_id="s1",
            stream_name="群A",
            chat_type="group",
            title="关注猫咪体检",
            content="记得关心下小橘体检结果",
            intensity=0.80,
            max_active=2,
            now=1001.0,
        )
        m_mid = await store.async_create(
            scope="session",
            stream_id="s1",
            stream_name="群A",
            chat_type="group",
            title="分享新游戏体验",
            content="想聊聊最近打的独立游戏关卡",
            intensity=0.65,
            max_active=2,
            now=1002.0,
        )

        # 超出容量 2 后，最低强度的 0.40 应被自动归档为 expired
        active = await store.async_list_motivations(scope="session", stream_id="s1", statuses=("active",))
        assert {item.id for item in active} == {m_high.id, m_mid.id}

        similar = await store.async_find_similar_active(
            scope="session",
            stream_id="s1",
            title="关注猫咪体检结果",
            content="记得问问小橘去医院体检怎么样了",
        )
        assert similar is not None
        assert similar.id == m_high.id
    finally:
        await store.async_close()


@pytest.mark.asyncio
async def test_store_per_record_decay_and_sql_proactive_filter(tmp_path: Path) -> None:
    store = MotivationStore(tmp_path / "motivations.db")
    await store.async_init()
    try:
        m_old = await store.async_create(
            scope="session",
            stream_id="s1",
            stream_name="群A",
            chat_type="group",
            title="旧想法",
            content="想问问今晚吃什么",
            intensity=0.30,
            urgency=0.20,
            proactive_ready=False,
            ttl_hours=72,
            now=10000.0,
        )
        # 在 t=17200 新建另一条动机，不应吃掉前 2 小时的全局衰减
        m_new = await store.async_create(
            scope="session",
            stream_id="s2",
            stream_name="群B",
            chat_type="group",
            title="新想法",
            content="想聊聊手冲咖啡",
            intensity=0.80,
            urgency=0.70,
            proactive_ready=True,
            ttl_hours=72,
            now=17200.0,
        )

        stats1 = await store.async_apply_decay_and_expire(
            decay_per_hour=0.05,
            expire_intensity_threshold=0.15,
            now=17200.0,
        )
        assert stats1 == {"decayed": 1, "expired": 0}
        after_old = await store.async_get_motivation(m_old.id)
        after_new = await store.async_get_motivation(m_new.id)
        assert after_old is not None and after_old.intensity == pytest.approx(0.20, abs=0.001)
        assert after_new is not None and after_new.intensity == pytest.approx(0.80, abs=0.001)

        # SQL 层主动唤醒候选应直接过滤掉非 proactive_ready 或低分项
        candidates = await store.async_list_proactive_candidates(
            min_intensity=0.68,
            min_urgency=0.50,
            max_proactive_count=2,
            limit=10,
        )
        assert [c.id for c in candidates] == [m_new.id]

        # 再经过 2 小时衰减 m_old 过期，m_new 降至 0.70
        stats2 = await store.async_apply_decay_and_expire(
            decay_per_hour=0.05,
            expire_intensity_threshold=0.15,
            now=24400.0,
        )
        assert stats2 == {"decayed": 1, "expired": 1}
        final_old = await store.async_get_motivation(m_old.id)
        assert final_old is not None and final_old.status == "expired"
    finally:
        await store.async_close()


@pytest.mark.asyncio
async def test_dormant_recall_matching_isolation_and_resurrection(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_motivations.db"
    # 构造缺少 last_recalled_at 的旧表，验证自动迁移。
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE motivations (
            id TEXT PRIMARY KEY,
            scope TEXT NOT NULL,
            stream_id TEXT NOT NULL,
            stream_name TEXT NOT NULL,
            chat_type TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            kind TEXT NOT NULL,
            trigger_hint TEXT NOT NULL DEFAULT '',
            source_excerpt TEXT NOT NULL DEFAULT '',
            intensity REAL NOT NULL,
            urgency REAL NOT NULL,
            proactive_ready INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            proactive_count INTEGER NOT NULL DEFAULT 0,
            mention_count INTEGER NOT NULL DEFAULT 1,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            last_reinforced_at REAL NOT NULL,
            last_proactive_at REAL NOT NULL DEFAULT 0,
            last_decayed_at REAL NOT NULL DEFAULT 0,
            expires_at REAL NOT NULL DEFAULT 0
        );
        """
    )
    conn.commit()
    conn.close()

    store = MotivationStore(db_path)
    await store.async_init()
    try:
        base_ts = 100_000.0
        # 在 s1 创建一条将被淡忘的露营动机
        dormant = await store.async_create(
            scope="session",
            stream_id="s1",
            stream_name="户外群",
            chat_type="group",
            title="露营装备清单",
            content="想问问大家天幕和卡式炉带了哪种",
            source_excerpt="这周末去湖边露营要带天幕",
            intensity=0.70,
            urgency=0.65,
            proactive_ready=True,
            max_active=1,
            now=base_ts,
        )
        await store.async_set_status(dormant.id, "expired", actor="scheduler", now=base_ts + 10.0)

        # 同时在 s1 放入一条活跃高分动机（容量为 1），验证重燃时不会把刚想起的自己裁剪掉
        active_other = await store.async_create(
            scope="session",
            stream_id="s1",
            stream_name="户外群",
            chat_type="group",
            title="周五聚餐地点",
            content="大家想吃火锅还是烧烤",
            intensity=0.80,
            urgency=0.50,
            max_active=1,
            now=base_ts + 20.0,
        )

        # 创建 paused / completed / dismissed 状态动机，均绝不应被召回
        for status_name, title_text in (
            ("paused", "天幕暂停测试"),
            ("completed", "露营完成测试"),
            ("dismissed", "天幕忽略测试"),
        ):
            item = await store.async_create(
                scope="session",
                stream_id="s1",
                stream_name="户外群",
                chat_type="group",
                title=title_text,
                content="关于天幕和露营的测试",
                max_active=5,
                now=base_ts + 25.0,
            )
            await store.async_set_status(item.id, status_name, actor="user", now=base_ts + 30.0)

        # 重建容量为 1 之后的活跃项：保持 active_other 在线，其他状态不进入沉睡索引
        await store.async_set_status(active_other.id, "active", actor="system", max_active=1, now=base_ts + 35.0)

        # 1. 停用词/无关闲聊不误触
        assert (
            store.find_cached_dormant_recall_for_session(
                "s1",
                "哈哈今天真的好累啊，大家早点睡",
                now=base_ts + 3600.0,
            )
            == []
        )

        # 2. 跨会话严格隔离：s2 聊到露营/天幕不会召回 s1 的沉睡动机
        assert (
            store.find_cached_dormant_recall_for_session(
                "s2",
                "这周末准备去湖边露营带天幕",
                now=base_ts + 3600.0,
            )
            == []
        )

        # 3. 超过保留期不召回
        assert (
            store.find_cached_dormant_recall_for_session(
                "s1",
                "这周末准备去湖边露营带天幕",
                retention_days=30,
                now=base_ts + 40 * 86400.0,
            )
            == []
        )

        # 4. 命中关键词成功无锁召回并温和恢复
        hits = store.find_cached_dormant_recall_for_session(
            "s1",
            "这周末你们去湖边露营带天幕了吗",
            retention_days=30,
            cooldown_hours=12,
            now=base_ts + 3600.0,
        )
        assert len(hits) == 1
        hit_item, hit_score, matched_terms = hits[0]
        assert hit_item.id == dormant.id
        assert hit_score >= 0.45
        assert matched_terms

        revived = await store.async_recall_motivation(
            dormant.id,
            revive_intensity=0.48,
            recall_ttl_hours=24,
            matched_terms=matched_terms,
            max_active=1,
            now=base_ts + 3600.0,
        )
        assert revived is not None
        assert revived.status == "active"
        assert revived.proactive_ready is False
        assert revived.intensity == pytest.approx(0.70, abs=0.001)
        assert revived.urgency == pytest.approx(0.35, abs=0.001)
        assert revived.last_recalled_at == pytest.approx(base_ts + 3600.0, abs=0.001)
        events = await store.async_list_events(limit=10)
        assert any(ev.event_type == "recalled" and ev.motivation_id == dormant.id for ev in events)

        # 5. 再次淡忘后进入冷却期：12 小时内不应重复被忽然想起
        await store.async_set_status(dormant.id, "expired", actor="scheduler", now=base_ts + 4000.0)
        assert (
            store.find_cached_dormant_recall_for_session(
                "s1",
                "这周末你们去湖边露营带天幕了吗",
                cooldown_hours=12,
                now=base_ts + 5000.0,
            )
            == []
        )
        after_cd = store.find_cached_dormant_recall_for_session(
            "s1",
            "这周末你们去湖边露营带天幕了吗",
            cooldown_hours=12,
            now=base_ts + 3600.0 + 13 * 3600.0,
        )
        assert [item.id for item, _, _ in after_cd] == [dormant.id]
    finally:
        await store.async_close()
