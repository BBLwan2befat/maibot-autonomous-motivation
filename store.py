"""基于 SQLite (WAL) 与无锁不可变内存快照的自主动机持久化存储。"""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import asyncio
import datetime
import re
import sqlite3
import threading
import time
import uuid

from .models import (
    CHAT_TYPES,
    GLOBAL_STREAM_ID,
    GLOBAL_STREAM_NAME,
    KINDS,
    SCOPES,
    STATUS_LABELS,
    STATUSES,
    ExtractionOutcome,
    Motivation,
    MotivationEvent,
    SessionActivity,
    clamp_unit,
)

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2}|[a-zA-Z0-9]{2,}")
_CJK_SEGMENT_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_CJK_PARTICLE_SPLIT_RE = re.compile(r"[的了吗呢吧啊呀哦嘛着过在和跟对给把被很挺太最也都就还又才再去来想要能会是有不没]+")
_RECALL_KEEP_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]")
_MAX_EVENT_ROWS = 500
_MAX_DORMANT_PER_BUCKET = 30

_RECALL_STOPWORDS: frozenset[str] = frozenset(
    {
        "今天", "明天", "昨天", "最近", "现在", "时候", "地方", "东西", "大家",
        "你们", "我们", "他们", "自己", "一下", "有点", "真的", "觉得", "感觉",
        "应该", "可能", "可以", "什么", "怎么", "为什么", "这个", "那个", "还是",
        "或者", "因为", "所以", "但是", "不过", "如果", "就是", "不是", "没有",
        "已经", "还在", "一直", "突然", "其实", "聊聊", "说说", "问问", "看看",
        "知道", "想起", "记得", "追问", "打听", "关注", "分享", "讨论", "计划",
        "想法", "事情", "问题", "哈哈", "呵呵", "嗯嗯", "好的", "谢谢", "晚安",
        "早安", "你好", "在吗", "周末", "晚上", "早上", "下午", "中午", "准备",
        "打算", "希望", "喜欢", "确实", "大概", "差不多", "好像", "这些", "那些",
        "这样", "那样", "这里", "那里", "不会", "不能",
        "the", "and", "for", "that", "this", "with", "have", "from", "just", "like",
    }
)


@dataclass(slots=True, frozen=True)
class _RecallTermSet:
    bigrams: frozenset[str]
    trigrams: frozenset[str]
    ascii_words: frozenset[str]


@dataclass(slots=True, frozen=True)
class _DormantIndexEntry:
    motivation: Motivation
    clean_title: str
    title_terms: _RecallTermSet
    excerpt_terms: _RecallTermSet
    body_terms: _RecallTermSet


def _normalize_recall_text(text: str) -> str:
    return "".join(_RECALL_KEEP_RE.findall(text.lower()))


def _extract_recall_terms(text: str) -> _RecallTermSet:
    """提取用于沉睡动机重燃的中文 2/3-gram 与英文词项（剔除停用词与助词）。"""
    lowered = text.lower()
    ascii_words = {
        word for word in _ASCII_WORD_RE.findall(lowered) if word not in _RECALL_STOPWORDS
    }
    bigrams: set[str] = set()
    trigrams: set[str] = set()
    for cjk_run in _CJK_SEGMENT_RE.findall(lowered):
        for chunk in _CJK_PARTICLE_SPLIT_RE.split(cjk_run):
            length = len(chunk)
            if length < 2:
                continue
            for idx in range(length - 1):
                bi = chunk[idx : idx + 2]
                if bi not in _RECALL_STOPWORDS:
                    bigrams.add(bi)
            if length >= 3:
                for idx in range(length - 2):
                    tri = chunk[idx : idx + 3]
                    if tri not in _RECALL_STOPWORDS:
                        trigrams.add(tri)
    return _RecallTermSet(
        bigrams=frozenset(bigrams),
        trigrams=frozenset(trigrams),
        ascii_words=frozenset(ascii_words),
    )


def _build_dormant_index_entry(motivation: Motivation) -> _DormantIndexEntry:
    return _DormantIndexEntry(
        motivation=motivation,
        clean_title=_normalize_recall_text(motivation.title),
        title_terms=_extract_recall_terms(motivation.title),
        excerpt_terms=_extract_recall_terms(motivation.source_excerpt),
        body_terms=_extract_recall_terms(f"{motivation.content} {motivation.trigger_hint}"),
    )


def _score_term_field(
    field_terms: _RecallTermSet,
    query_terms: _RecallTermSet,
    *,
    is_title: bool,
) -> Tuple[float, List[str]]:
    min_ascii_len = 2 if is_title else 3
    tri_matches = sorted(field_terms.trigrams & query_terms.trigrams)
    ascii_matches = sorted(
        w for w in (field_terms.ascii_words & query_terms.ascii_words) if len(w) >= min_ascii_len
    )
    bi_matches = sorted(field_terms.bigrams & query_terms.bigrams)

    if tri_matches:
        return min(1.0, 0.55 + 0.15 * len(tri_matches)), tri_matches + ascii_matches + bi_matches
    if ascii_matches:
        return min(1.0, 0.55 + 0.15 * len(ascii_matches)), ascii_matches + bi_matches
    if len(bi_matches) >= 2:
        return min(0.85, 0.48 + 0.12 * len(bi_matches)), bi_matches
    if is_title and len(bi_matches) == 1 and len(field_terms.bigrams) <= 3:
        return 0.50, bi_matches
    return 0.0, []


def score_dormant_recall(entry: _DormantIndexEntry, query_text: str) -> Tuple[float, List[str]]:
    """计算当前消息与单条沉睡动机之间的关键词重燃相关度与命中词。"""
    norm_query = _normalize_recall_text(query_text)
    if len(norm_query) < 2:
        return 0.0, []
    query_terms = _extract_recall_terms(query_text)

    if len(entry.clean_title) >= 3 and entry.clean_title in norm_query:
        title_score = 0.95
        title_hits = [entry.motivation.title.strip()]
    else:
        title_score, title_hits = _score_term_field(entry.title_terms, query_terms, is_title=True)

    excerpt_score, excerpt_hits = _score_term_field(entry.excerpt_terms, query_terms, is_title=False)
    body_score, body_hits = _score_term_field(entry.body_terms, query_terms, is_title=False)

    weighted = [
        (title_score * 1.0, title_hits),
        (excerpt_score * 0.92, excerpt_hits),
        (body_score * 0.80, body_hits),
    ]
    positive_fields = sum(1 for raw_s, _ in weighted if raw_s > 0.0)
    best_score = max(raw_s for raw_s, _ in weighted)
    if best_score <= 0.0:
        return 0.0, []

    if positive_fields >= 2:
        best_score += 0.08
    final_score = round(min(1.0, best_score), 4)

    seen: set[str] = set()
    matched: List[str] = []
    for _, hits in weighted:
        for term in hits:
            if term and term not in seen:
                seen.add(term)
                matched.append(term)
                if len(matched) >= 5:
                    return final_score, matched
    return final_score, matched


def compute_dormant_recall_score(motivation: Motivation, query_text: str) -> Tuple[float, List[str]]:
    """便捷纯函数：直接对 Motivation 对象计算沉睡重燃相关度。"""
    return score_dormant_recall(_build_dormant_index_entry(motivation), query_text)


def _normalize_text_for_similarity(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def _text_bigrams(text: str) -> set[str]:
    normalized = _normalize_text_for_similarity(text)
    if not normalized:
        return set()
    tokens = set(_TOKEN_RE.findall(normalized))
    if len(normalized) >= 2:
        for index in range(len(normalized) - 1):
            pair = normalized[index : index + 2]
            if not pair.isspace():
                tokens.add(pair)
    return tokens


def compute_similarity(title_a: str, content_a: str, title_b: str, content_b: str) -> float:
    """计算两条动机的标题与内容相似度（用于去重与合并强化）。"""
    norm_title_a = _normalize_text_for_similarity(title_a)
    norm_title_b = _normalize_text_for_similarity(title_b)
    if norm_title_a and norm_title_b and norm_title_a == norm_title_b:
        return 1.0
    if norm_title_a and norm_title_b and (norm_title_a in norm_title_b or norm_title_b in norm_title_a):
        return 0.85

    title_grams_a = _text_bigrams(title_a)
    title_grams_b = _text_bigrams(title_b)
    title_score = 0.0
    if title_grams_a and title_grams_b:
        title_score = len(title_grams_a & title_grams_b) / len(title_grams_a | title_grams_b)

    body_grams_a = _text_bigrams(f"{title_a}{content_a}")
    body_grams_b = _text_bigrams(f"{title_b}{content_b}")
    body_score = 0.0
    if body_grams_a and body_grams_b:
        body_score = len(body_grams_a & body_grams_b) / len(body_grams_a | body_grams_b)

    return round(max(title_score, 0.55 * title_score + 0.45 * body_score), 4)


def _row_to_motivation(row: sqlite3.Row) -> Motivation:
    keys = row.keys()
    last_decayed_at = float(row["last_decayed_at"]) if "last_decayed_at" in keys else float(row["last_reinforced_at"])
    last_recalled_at = float(row["last_recalled_at"]) if "last_recalled_at" in keys else 0.0
    return Motivation(
        id=str(row["id"]),
        scope=str(row["scope"]),
        stream_id=str(row["stream_id"]),
        stream_name=str(row["stream_name"]),
        chat_type=str(row["chat_type"]),
        title=str(row["title"]),
        content=str(row["content"]),
        kind=str(row["kind"]),
        trigger_hint=str(row["trigger_hint"]),
        source_excerpt=str(row["source_excerpt"]),
        intensity=float(row["intensity"]),
        urgency=float(row["urgency"]),
        proactive_ready=bool(row["proactive_ready"]),
        status=str(row["status"]),
        proactive_count=int(row["proactive_count"]),
        mention_count=int(row["mention_count"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
        last_reinforced_at=float(row["last_reinforced_at"]),
        last_proactive_at=float(row["last_proactive_at"]),
        expires_at=float(row["expires_at"]),
        last_decayed_at=last_decayed_at,
        last_recalled_at=last_recalled_at,
    )


def _row_to_event(row: sqlite3.Row) -> MotivationEvent:
    return MotivationEvent(
        id=int(row["id"]),
        motivation_id=str(row["motivation_id"]),
        motivation_title=str(row["motivation_title"]),
        event_type=str(row["event_type"]),
        actor=str(row["actor"]),
        stream_name=str(row["stream_name"]),
        detail=str(row["detail"]),
        created_at=float(row["created_at"]),
    )


def _row_to_activity(row: sqlite3.Row) -> SessionActivity:
    return SessionActivity(
        stream_id=str(row["stream_id"]),
        stream_name=str(row["stream_name"]),
        chat_type=str(row["chat_type"]),
        platform=str(row["platform"]),
        pending_message_count=int(row["pending_message_count"]),
        last_message_at=float(row["last_message_at"]),
        last_bot_message_at=float(row["last_bot_message_at"]),
        last_extracted_at=float(row["last_extracted_at"]),
        last_proactive_at=float(row["last_proactive_at"]),
    )


class MotivationStore:
    """线程安全的 SQLite 自主动机仓库，附带无锁不可变快照供 Hook 零阻塞读取。"""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._drain_cond = threading.Condition(self._lock)
        self._closed = False
        self._active_ops = 0
        self._conn: Optional[sqlite3.Connection] = None
        # 原子替换整组不可变元组，读取端无需获取数据库锁。
        self._cache_snapshot: Tuple[Dict[str, Tuple[Motivation, ...]], Tuple[Motivation, ...]] = ({}, ())
        self._dormant_snapshot: Tuple[
            Dict[str, Tuple[_DormantIndexEntry, ...]],
            Tuple[_DormantIndexEntry, ...],
        ] = ({}, ())

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def is_closed(self) -> bool:
        return self._closed

    @contextmanager
    def _operation(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._closed:
                raise RuntimeError("MotivationStore 已关闭，拒绝新的数据库操作")
            self._active_ops += 1
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("MotivationStore 已关闭，拒绝新的数据库操作")
                conn = self._ensure_conn_locked()
                try:
                    yield conn
                except Exception:
                    if conn.in_transaction:
                        conn.rollback()
                    raise
        finally:
            with self._lock:
                self._active_ops -= 1
                if self._active_ops == 0:
                    self._drain_cond.notify_all()

    def _ensure_conn_locked(self) -> sqlite3.Connection:
        if self._conn is None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self._db_path), check_same_thread=False, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            self._conn = conn
        return self._conn

    def init_sync(self) -> None:
        with self._operation() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS motivations (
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
                    last_recalled_at REAL NOT NULL DEFAULT 0,
                    expires_at REAL NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_motivations_scope_status
                    ON motivations(scope, status, intensity DESC);
                CREATE INDEX IF NOT EXISTS idx_motivations_stream_status
                    ON motivations(stream_id, status, intensity DESC);

                CREATE TABLE IF NOT EXISTS motivation_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    motivation_id TEXT NOT NULL,
                    motivation_title TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    stream_name TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_motivation_events_created_at
                    ON motivation_events(created_at DESC);

                CREATE TABLE IF NOT EXISTS session_activity (
                    stream_id TEXT PRIMARY KEY,
                    stream_name TEXT NOT NULL,
                    chat_type TEXT NOT NULL,
                    platform TEXT NOT NULL DEFAULT '',
                    pending_message_count INTEGER NOT NULL DEFAULT 0,
                    last_message_at REAL NOT NULL DEFAULT 0,
                    last_bot_message_at REAL NOT NULL DEFAULT 0,
                    last_extracted_at REAL NOT NULL DEFAULT 0,
                    last_proactive_at REAL NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS meta_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            columns = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(motivations)").fetchall()
            }
            if "last_decayed_at" not in columns:
                conn.execute("ALTER TABLE motivations ADD COLUMN last_decayed_at REAL NOT NULL DEFAULT 0")
                conn.execute("UPDATE motivations SET last_decayed_at = last_reinforced_at WHERE last_decayed_at <= 0")
            if "last_recalled_at" not in columns:
                conn.execute("ALTER TABLE motivations ADD COLUMN last_recalled_at REAL NOT NULL DEFAULT 0")
            conn.commit()
            self._refresh_cache_locked(conn)

    def close_sync(self, timeout_seconds: float = 10.0) -> None:
        deadline = time.monotonic() + max(timeout_seconds, 0.5)
        with self._lock:
            self._closed = True
            while self._active_ops > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._drain_cond.wait(timeout=remaining)
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _refresh_cache_locked(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            """
            SELECT * FROM motivations
            WHERE status = 'active'
            ORDER BY intensity DESC, urgency DESC, updated_at DESC
            """
        ).fetchall()
        by_stream: Dict[str, List[Motivation]] = {}
        globals_list: List[Motivation] = []
        for row in rows:
            item = _row_to_motivation(row)
            if item.scope == "global":
                globals_list.append(item)
            else:
                by_stream.setdefault(item.stream_id, []).append(item)
        frozen_by_stream = {key: tuple(value) for key, value in by_stream.items()}
        self._cache_snapshot = (frozen_by_stream, tuple(globals_list))

        dormant_rows = conn.execute(
            """
            SELECT * FROM motivations
            WHERE status = 'expired'
            ORDER BY updated_at DESC
            """
        ).fetchall()
        dormant_by_stream: Dict[str, List[_DormantIndexEntry]] = {}
        dormant_globals: List[_DormantIndexEntry] = []
        for row in dormant_rows:
            item = _row_to_motivation(row)
            if item.scope == "global":
                if len(dormant_globals) < _MAX_DORMANT_PER_BUCKET:
                    dormant_globals.append(_build_dormant_index_entry(item))
            else:
                bucket = dormant_by_stream.setdefault(item.stream_id, [])
                if len(bucket) < _MAX_DORMANT_PER_BUCKET:
                    bucket.append(_build_dormant_index_entry(item))
        frozen_dormant_by_stream = {key: tuple(value) for key, value in dormant_by_stream.items()}
        self._dormant_snapshot = (frozen_dormant_by_stream, tuple(dormant_globals))

    def _record_event_locked(
        self,
        conn: sqlite3.Connection,
        *,
        motivation_id: str,
        motivation_title: str,
        event_type: str,
        actor: str,
        stream_name: str,
        detail: str,
        now: float,
    ) -> None:
        conn.execute(
            """
            INSERT INTO motivation_events (
                motivation_id, motivation_title, event_type, actor, stream_name, detail, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (motivation_id, motivation_title[:120], event_type, actor, stream_name, detail[:500], now),
        )
        conn.execute(
            """
            DELETE FROM motivation_events
            WHERE id NOT IN (
                SELECT id FROM motivation_events ORDER BY id DESC LIMIT ?
            )
            """,
            (_MAX_EVENT_ROWS,),
        )

    def get_cached_active_for_session(
        self,
        stream_id: str,
        *,
        min_intensity: float = 0.0,
        max_session: int = 3,
        max_global: int = 2,
        include_global: bool = True,
    ) -> Tuple[List[Motivation], List[Motivation]]:
        """无锁读取不可变内存快照缓存，避免阻塞 Runner 事件循环。"""
        by_stream, globals_tuple = self._cache_snapshot
        session_items = [
            item for item in by_stream.get(stream_id, ()) if item.intensity >= min_intensity
        ][:max_session]
        global_items = (
            [item for item in globals_tuple if item.intensity >= min_intensity][:max_global]
            if include_global and max_global > 0
            else []
        )
        return session_items, global_items

    def find_cached_dormant_recall_for_session(
        self,
        stream_id: str,
        query_text: str,
        *,
        include_global: bool = True,
        retention_days: int = 30,
        cooldown_hours: int = 12,
        min_score: float = 0.45,
        max_items: int = 1,
        now: Optional[float] = None,
    ) -> List[Tuple[Motivation, float, List[str]]]:
        """无锁检索当前会话（及可选全局池）中因关键词被重新勾起的沉睡动机。"""
        if not stream_id or not query_text.strip() or max_items <= 0:
            return []
        ts = time.time() if now is None else float(now)
        min_updated_at = ts - max(int(retention_days), 1) * 86400.0
        cooldown_sec = max(int(cooldown_hours), 1) * 3600.0

        dormant_by_stream, dormant_globals = self._dormant_snapshot
        candidates: List[_DormantIndexEntry] = list(dormant_by_stream.get(stream_id, ()))
        if include_global:
            candidates.extend(dormant_globals)
        if not candidates:
            return []

        hits: List[Tuple[float, float, Motivation, List[str]]] = []
        for entry in candidates:
            item = entry.motivation
            if item.updated_at < min_updated_at:
                continue
            if item.last_recalled_at > 0 and (ts - item.last_recalled_at) < cooldown_sec:
                continue
            score, matched_terms = score_dormant_recall(entry, query_text)
            if score >= min_score:
                hits.append((score, item.updated_at, item, matched_terms))

        hits.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        return [(item, score, matched_terms) for score, _, item, matched_terms in hits[:max_items]]

    def _get_meta_locked(self, conn: sqlite3.Connection, key: str, default: str = "") -> str:
        row = conn.execute("SELECT value FROM meta_state WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    def _set_meta_locked(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            """
            INSERT INTO meta_state (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )

    def get_meta_sync(self, key: str, default: str = "") -> str:
        with self._operation() as conn:
            return self._get_meta_locked(conn, key, default)

    def set_meta_sync(self, key: str, value: str) -> None:
        with self._operation() as conn:
            self._set_meta_locked(conn, key, value)
            conn.commit()

    def _find_similar_active_locked(
        self,
        conn: sqlite3.Connection,
        *,
        scope: str,
        stream_id: str,
        title: str,
        content: str,
        threshold: float = 0.58,
    ) -> Optional[Motivation]:
        if scope == "global":
            rows = conn.execute(
                "SELECT * FROM motivations WHERE scope = 'global' AND status IN ('active', 'paused')"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM motivations WHERE scope = 'session' AND stream_id = ? AND status IN ('active', 'paused')",
                (stream_id,),
            ).fetchall()
        best_item: Optional[Motivation] = None
        best_score = 0.0
        for row in rows:
            candidate = _row_to_motivation(row)
            score = compute_similarity(title, content, candidate.title, candidate.content)
            if score > best_score:
                best_score = score
                best_item = candidate
        if best_item is not None and best_score >= threshold:
            return best_item
        return None

    def find_similar_active_sync(
        self,
        *,
        scope: str,
        stream_id: str,
        title: str,
        content: str,
        threshold: float = 0.58,
    ) -> Optional[Motivation]:
        with self._operation() as conn:
            return self._find_similar_active_locked(
                conn,
                scope=scope,
                stream_id=stream_id,
                title=title,
                content=content,
                threshold=threshold,
            )

    def _insert_motivation_locked(
        self,
        conn: sqlite3.Connection,
        *,
        scope: str,
        stream_id: str,
        stream_name: str,
        chat_type: str,
        title: str,
        content: str,
        kind: str,
        trigger_hint: str,
        source_excerpt: str,
        intensity: float,
        urgency: float,
        proactive_ready: bool,
        ttl_hours: int,
        actor: str,
        max_active: int,
        now: float,
    ) -> Motivation:
        if scope not in SCOPES:
            raise ValueError(f"不支持的动机作用域: {scope}")
        if chat_type not in CHAT_TYPES:
            raise ValueError(f"不支持的聊天类型: {chat_type}")
        normalized_kind = kind if kind in KINDS else "curiosity"
        normalized_title = title.strip()[:80]
        normalized_content = content.strip()[:400]
        if not normalized_title or not normalized_content:
            raise ValueError("动机标题和内容不能为空")
        resolved_stream_id = GLOBAL_STREAM_ID if scope == "global" else stream_id.strip()
        resolved_stream_name = GLOBAL_STREAM_NAME if scope == "global" else stream_name.strip()
        resolved_chat_type = "global" if scope == "global" else chat_type
        if not resolved_stream_id:
            raise ValueError("局部动机必须提供真实的 stream_id")

        expires_at = now + max(int(ttl_hours), 1) * 3600.0 if ttl_hours > 0 else 0.0
        motivation_id = uuid.uuid4().hex[:10]
        clamped_intensity = clamp_unit(intensity, 0.55)
        clamped_urgency = clamp_unit(urgency, 0.35)

        conn.execute(
            """
            INSERT INTO motivations (
                id, scope, stream_id, stream_name, chat_type, title, content, kind,
                trigger_hint, source_excerpt, intensity, urgency, proactive_ready,
                status, proactive_count, mention_count, created_at, updated_at,
                last_reinforced_at, last_proactive_at, last_decayed_at, last_recalled_at, expires_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', 0, 1, ?, ?, ?, 0, ?, 0, ?)
            """,
            (
                motivation_id,
                scope,
                resolved_stream_id,
                resolved_stream_name,
                resolved_chat_type,
                normalized_title,
                normalized_content,
                normalized_kind,
                trigger_hint.strip()[:200],
                source_excerpt.strip()[:240],
                clamped_intensity,
                clamped_urgency,
                1 if proactive_ready else 0,
                now,
                now,
                now,
                now,
                expires_at,
            ),
        )
        self._record_event_locked(
            conn,
            motivation_id=motivation_id,
            motivation_title=normalized_title,
            event_type="created",
            actor=actor,
            stream_name=resolved_stream_name,
            detail=(
                f"新增动机（强度 {int(round(clamped_intensity * 100))}%，"
                f"紧迫度 {int(round(clamped_urgency * 100))}%）：{normalized_content[:120]}"
            ),
            now=now,
        )
        self._enforce_capacity_locked(
            conn,
            scope=scope,
            stream_id=resolved_stream_id,
            max_active=max_active,
            now=now,
        )
        row = conn.execute("SELECT * FROM motivations WHERE id = ?", (motivation_id,)).fetchone()
        assert row is not None
        return _row_to_motivation(row)

    def create_sync(
        self,
        *,
        scope: str,
        stream_id: str,
        stream_name: str,
        chat_type: str,
        title: str,
        content: str,
        kind: str = "curiosity",
        trigger_hint: str = "",
        source_excerpt: str = "",
        intensity: float = 0.55,
        urgency: float = 0.35,
        proactive_ready: bool = False,
        ttl_hours: int = 72,
        actor: str = "extractor",
        max_active: int = 5,
        now: Optional[float] = None,
    ) -> Motivation:
        ts = time.time() if now is None else float(now)
        with self._operation() as conn:
            created = self._insert_motivation_locked(
                conn,
                scope=scope,
                stream_id=stream_id,
                stream_name=stream_name,
                chat_type=chat_type,
                title=title,
                content=content,
                kind=kind,
                trigger_hint=trigger_hint,
                source_excerpt=source_excerpt,
                intensity=intensity,
                urgency=urgency,
                proactive_ready=proactive_ready,
                ttl_hours=ttl_hours,
                actor=actor,
                max_active=max_active,
                now=ts,
            )
            conn.commit()
            self._refresh_cache_locked(conn)
            return created

    def _enforce_capacity_locked(
        self,
        conn: sqlite3.Connection,
        *,
        scope: str,
        stream_id: str,
        max_active: int,
        now: float,
        protected_id: str = "",
    ) -> int:
        if max_active < 1:
            return 0
        if scope == "global":
            rows = conn.execute(
                """
                SELECT id, title, stream_name FROM motivations
                WHERE scope = 'global' AND status = 'active'
                ORDER BY intensity DESC, urgency DESC, updated_at DESC
                """
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, title, stream_name FROM motivations
                WHERE scope = 'session' AND stream_id = ? AND status = 'active'
                ORDER BY intensity DESC, urgency DESC, updated_at DESC
                """,
                (stream_id,),
            ).fetchall()
        if len(rows) <= max_active:
            return 0
        overflow_count = len(rows) - max_active
        candidates = [row for row in reversed(rows) if str(row["id"]) != protected_id]
        overflow = candidates[:overflow_count]
        for row in overflow:
            conn.execute(
                "UPDATE motivations SET status = 'expired', updated_at = ? WHERE id = ?",
                (now, row["id"]),
            )
            self._record_event_locked(
                conn,
                motivation_id=str(row["id"]),
                motivation_title=str(row["title"]),
                event_type="expired",
                actor="system",
                stream_name=str(row["stream_name"]),
                detail="超出活跃容量上限，已淡忘沉睡",
                now=now,
            )
        return len(overflow)

    def _reinforce_locked(
        self,
        conn: sqlite3.Connection,
        motivation_id: str,
        *,
        intensity_delta: float = 0.12,
        urgency_delta: float = 0.08,
        proactive_ready: Optional[bool] = None,
        note: str = "",
        ttl_hours: Optional[int] = None,
        actor: str = "extractor",
        now: float,
    ) -> Optional[Motivation]:
        row = conn.execute("SELECT * FROM motivations WHERE id = ?", (motivation_id,)).fetchone()
        if row is None:
            return None
        existing = _row_to_motivation(row)
        # 自动强化不擅自恢复用户手动暂停的动机。
        if existing.status != "active":
            return None
        new_intensity = clamp_unit(existing.intensity + intensity_delta, existing.intensity)
        new_urgency = clamp_unit(existing.urgency + urgency_delta, existing.urgency)
        new_proactive_ready = existing.proactive_ready if proactive_ready is None else bool(proactive_ready)
        new_expires_at = (
            now + max(int(ttl_hours), 1) * 3600.0
            if ttl_hours is not None and ttl_hours > 0
            else existing.expires_at
        )
        conn.execute(
            """
            UPDATE motivations
            SET intensity = ?, urgency = ?, proactive_ready = ?,
                mention_count = mention_count + 1, updated_at = ?, last_reinforced_at = ?,
                last_decayed_at = ?, expires_at = ?
            WHERE id = ?
            """,
            (
                new_intensity,
                new_urgency,
                1 if new_proactive_ready else 0,
                now,
                now,
                now,
                new_expires_at,
                motivation_id,
            ),
        )
        detail = (
            f"动机被强化（{int(round(existing.intensity * 100))}% -> {int(round(new_intensity * 100))}%）"
            + (f"：{note.strip()}" if note.strip() else "")
        )
        self._record_event_locked(
            conn,
            motivation_id=existing.id,
            motivation_title=existing.title,
            event_type="reinforced",
            actor=actor,
            stream_name=existing.stream_name,
            detail=detail,
            now=now,
        )
        updated = conn.execute("SELECT * FROM motivations WHERE id = ?", (motivation_id,)).fetchone()
        assert updated is not None
        return _row_to_motivation(updated)

    def reinforce_sync(
        self,
        motivation_id: str,
        *,
        intensity_delta: float = 0.12,
        urgency_delta: float = 0.08,
        proactive_ready: Optional[bool] = None,
        note: str = "",
        ttl_hours: Optional[int] = None,
        actor: str = "extractor",
        now: Optional[float] = None,
    ) -> Optional[Motivation]:
        ts = time.time() if now is None else float(now)
        with self._operation() as conn:
            updated = self._reinforce_locked(
                conn,
                motivation_id,
                intensity_delta=intensity_delta,
                urgency_delta=urgency_delta,
                proactive_ready=proactive_ready,
                note=note,
                ttl_hours=ttl_hours,
                actor=actor,
                now=ts,
            )
            if updated is not None:
                conn.commit()
                self._refresh_cache_locked(conn)
            return updated

    def _set_status_locked(
        self,
        conn: sqlite3.Connection,
        motivation_id: str,
        status: str,
        *,
        actor: str = "user",
        note: str = "",
        max_active: int = 5,
        now: float,
    ) -> Optional[Motivation]:
        if status not in STATUSES:
            raise ValueError(f"不支持的动机状态: {status}")
        row = conn.execute("SELECT * FROM motivations WHERE id = ?", (motivation_id,)).fetchone()
        if row is None:
            return None
        existing = _row_to_motivation(row)
        new_expires_at = existing.expires_at
        new_decayed_at = existing.last_decayed_at
        if status == "active":
            new_decayed_at = now
            if existing.expires_at > 0 and existing.expires_at <= now:
                new_expires_at = now + 24 * 3600.0
        conn.execute(
            "UPDATE motivations SET status = ?, updated_at = ?, last_decayed_at = ?, expires_at = ? WHERE id = ?",
            (status, now, new_decayed_at, new_expires_at, motivation_id),
        )
        status_label = STATUS_LABELS.get(status, status)
        detail = f"状态变更为「{status_label}」" + (f"：{note.strip()}" if note.strip() else "")
        self._record_event_locked(
            conn,
            motivation_id=existing.id,
            motivation_title=existing.title,
            event_type=status,
            actor=actor,
            stream_name=existing.stream_name,
            detail=detail,
            now=now,
        )
        if status == "active":
            self._enforce_capacity_locked(
                conn,
                scope=existing.scope,
                stream_id=existing.stream_id,
                max_active=max_active,
                now=now,
            )
        updated = conn.execute("SELECT * FROM motivations WHERE id = ?", (motivation_id,)).fetchone()
        assert updated is not None
        return _row_to_motivation(updated)

    def apply_extraction_batch_sync(
        self,
        *,
        stream_id: str,
        stream_name: str,
        chat_type: str,
        complete_ops: Sequence[Dict[str, Any]],
        reinforce_ops: Sequence[Dict[str, Any]],
        create_ops: Sequence[Dict[str, Any]],
        global_ops: Sequence[Dict[str, Any]],
        consumed_messages: int,
        default_ttl_hours: int,
        global_ttl_hours: int,
        max_active_session: int,
        max_active_global: int,
        allow_global: bool,
        now: Optional[float] = None,
    ) -> ExtractionOutcome:
        """在单个 SQLite 事务内原子提交整批提炼结果并扣减已消费消息水位。"""
        ts = time.time() if now is None else float(now)
        outcome = ExtractionOutcome()
        with self._operation() as conn:
            for op in complete_ops:
                mid = str(op["id"])
                updated = self._set_status_locked(
                    conn,
                    mid,
                    "completed",
                    actor="extractor",
                    note=str(op.get("note") or "聊天中已自然完结"),
                    now=ts,
                )
                if updated is not None:
                    outcome.completed.append(updated.id)

            for op in reinforce_ops:
                mid = str(op["id"])
                if mid in outcome.completed:
                    continue
                updated = self._reinforce_locked(
                    conn,
                    mid,
                    intensity_delta=float(op["intensity_delta"]),
                    urgency_delta=float(op["urgency_delta"]),
                    proactive_ready=op.get("proactive_ready"),
                    note=str(op.get("note") or ""),
                    ttl_hours=default_ttl_hours,
                    actor="extractor",
                    now=ts,
                )
                if updated is not None:
                    outcome.reinforced.append(updated.id)

            for op in create_ops:
                title = str(op["title"])
                content = str(op["content"])
                similar = self._find_similar_active_locked(
                    conn,
                    scope="session",
                    stream_id=stream_id,
                    title=title,
                    content=content,
                )
                if similar is not None:
                    if similar.status == "active":
                        updated = self._reinforce_locked(
                            conn,
                            similar.id,
                            intensity_delta=0.12,
                            urgency_delta=0.06,
                            proactive_ready=True if op["proactive_ready"] else None,
                            note=f"新对话再次触及类似念头「{title}」",
                            ttl_hours=default_ttl_hours,
                            actor="extractor",
                            now=ts,
                        )
                        if updated is not None and updated.id not in outcome.reinforced:
                            outcome.reinforced.append(updated.id)
                    continue

                created = self._insert_motivation_locked(
                    conn,
                    scope="session",
                    stream_id=stream_id,
                    stream_name=stream_name,
                    chat_type=chat_type,
                    title=title,
                    content=content,
                    kind=str(op["kind"]),
                    trigger_hint=str(op["trigger_hint"]),
                    source_excerpt=str(op["source_excerpt"]),
                    intensity=float(op["intensity"]),
                    urgency=float(op["urgency"]),
                    proactive_ready=bool(op["proactive_ready"]),
                    ttl_hours=default_ttl_hours,
                    actor="extractor",
                    max_active=max_active_session,
                    now=ts,
                )
                outcome.created.append(created.id)

            if allow_global:
                for op in global_ops:
                    title = str(op["title"])
                    content = str(op["content"])
                    similar_global = self._find_similar_active_locked(
                        conn,
                        scope="global",
                        stream_id=GLOBAL_STREAM_ID,
                        title=title,
                        content=content,
                    )
                    if similar_global is not None:
                        if similar_global.status == "active":
                            self._reinforce_locked(
                                conn,
                                similar_global.id,
                                intensity_delta=0.10,
                                urgency_delta=0.0,
                                proactive_ready=False,
                                note=f"跨会话再次强化兴趣「{title}」",
                                ttl_hours=global_ttl_hours,
                                actor="extractor",
                                now=ts,
                            )
                        continue
                    created_global = self._insert_motivation_locked(
                        conn,
                        scope="global",
                        stream_id=GLOBAL_STREAM_ID,
                        stream_name=GLOBAL_STREAM_NAME,
                        chat_type="global",
                        title=title,
                        content=content,
                        kind=str(op["kind"]),
                        trigger_hint=str(op["trigger_hint"]),
                        source_excerpt="",
                        intensity=float(op["intensity"]),
                        urgency=0.15,
                        proactive_ready=False,
                        ttl_hours=global_ttl_hours,
                        actor="extractor",
                        max_active=max_active_global,
                        now=ts,
                    )
                    outcome.global_created.append(created_global.id)

            self._consume_pending_locked(conn, stream_id=stream_id, consumed_count=consumed_messages, now=ts)
            conn.commit()
            self._refresh_cache_locked(conn)
        return outcome

    def update_sync(
        self,
        motivation_id: str,
        *,
        title: Optional[str] = None,
        content: Optional[str] = None,
        kind: Optional[str] = None,
        trigger_hint: Optional[str] = None,
        intensity: Optional[float] = None,
        urgency: Optional[float] = None,
        proactive_ready: Optional[bool] = None,
        status: Optional[str] = None,
        note: str = "",
        actor: str = "bot",
        now: Optional[float] = None,
    ) -> Optional[Motivation]:
        ts = time.time() if now is None else float(now)
        with self._operation() as conn:
            row = conn.execute("SELECT * FROM motivations WHERE id = ?", (motivation_id,)).fetchone()
            if row is None:
                return None
            existing = _row_to_motivation(row)
            new_title = title.strip()[:80] if title is not None and title.strip() else existing.title
            new_content = content.strip()[:400] if content is not None and content.strip() else existing.content
            new_kind = kind if kind is not None and kind in KINDS else existing.kind
            new_trigger = trigger_hint.strip()[:200] if trigger_hint is not None else existing.trigger_hint
            new_intensity = clamp_unit(intensity, existing.intensity) if intensity is not None else existing.intensity
            new_urgency = clamp_unit(urgency, existing.urgency) if urgency is not None else existing.urgency
            new_proactive = existing.proactive_ready if proactive_ready is None else bool(proactive_ready)
            new_status = status if status is not None and status in STATUSES else existing.status
            conn.execute(
                """
                UPDATE motivations
                SET title = ?, content = ?, kind = ?, trigger_hint = ?,
                    intensity = ?, urgency = ?, proactive_ready = ?, status = ?,
                    updated_at = ?, last_decayed_at = ?
                WHERE id = ?
                """,
                (
                    new_title,
                    new_content,
                    new_kind,
                    new_trigger,
                    new_intensity,
                    new_urgency,
                    1 if new_proactive else 0,
                    new_status,
                    ts,
                    ts if intensity is not None else existing.last_decayed_at,
                    motivation_id,
                ),
            )
            detail = f"更新动机（状态：{STATUS_LABELS.get(new_status, new_status)}，强度 {int(round(new_intensity * 100))}%）"
            if note.strip():
                detail += f"：{note.strip()}"
            self._record_event_locked(
                conn,
                motivation_id=existing.id,
                motivation_title=new_title,
                event_type="updated",
                actor=actor,
                stream_name=existing.stream_name,
                detail=detail,
                now=ts,
            )
            conn.commit()
            self._refresh_cache_locked(conn)
            updated = conn.execute("SELECT * FROM motivations WHERE id = ?", (motivation_id,)).fetchone()
            assert updated is not None
            return _row_to_motivation(updated)

    def set_status_sync(
        self,
        motivation_id: str,
        status: str,
        *,
        actor: str = "user",
        note: str = "",
        max_active: int = 5,
        now: Optional[float] = None,
    ) -> Optional[Motivation]:
        ts = time.time() if now is None else float(now)
        with self._operation() as conn:
            updated = self._set_status_locked(
                conn,
                motivation_id,
                status,
                actor=actor,
                note=note,
                max_active=max_active,
                now=ts,
            )
            if updated is not None:
                conn.commit()
                self._refresh_cache_locked(conn)
            return updated

    def recall_motivation_sync(
        self,
        motivation_id: str,
        *,
        revive_intensity: float = 0.48,
        recall_ttl_hours: int = 24,
        matched_terms: Sequence[str] = (),
        max_active: int = 5,
        now: Optional[float] = None,
    ) -> Optional[Motivation]:
        """温和重燃一条已淡忘沉睡（expired）的动机回短暂活跃态，绝不唤醒 paused/completed/dismissed。"""
        ts = time.time() if now is None else float(now)
        with self._operation() as conn:
            row = conn.execute("SELECT * FROM motivations WHERE id = ?", (motivation_id,)).fetchone()
            if row is None:
                return None
            existing = _row_to_motivation(row)
            if existing.status != "expired":
                return None

            new_intensity = max(existing.intensity, clamp_unit(revive_intensity, 0.48))
            new_urgency = min(existing.urgency, 0.35)
            new_expires_at = ts + max(int(recall_ttl_hours), 1) * 3600.0
            conn.execute(
                """
                UPDATE motivations
                SET status = 'active',
                    intensity = ?,
                    urgency = ?,
                    proactive_ready = 0,
                    mention_count = mention_count + 1,
                    updated_at = ?,
                    last_reinforced_at = ?,
                    last_decayed_at = ?,
                    last_recalled_at = ?,
                    expires_at = ?
                WHERE id = ?
                """,
                (
                    new_intensity,
                    new_urgency,
                    ts,
                    ts,
                    ts,
                    ts,
                    new_expires_at,
                    motivation_id,
                ),
            )
            terms_text = "、".join(term for term in matched_terms[:5] if term)
            detail = (
                f"聊到关键词{'「' + terms_text + '」' if terms_text else ''}忽然想起，"
                f"温和恢复至 {int(round(new_intensity * 100))}%"
            )
            self._record_event_locked(
                conn,
                motivation_id=existing.id,
                motivation_title=existing.title,
                event_type="recalled",
                actor="system",
                stream_name=existing.stream_name,
                detail=detail,
                now=ts,
            )
            self._enforce_capacity_locked(
                conn,
                scope=existing.scope,
                stream_id=existing.stream_id,
                max_active=max_active,
                now=ts,
                protected_id=motivation_id,
            )
            conn.commit()
            self._refresh_cache_locked(conn)
            updated = conn.execute("SELECT * FROM motivations WHERE id = ?", (motivation_id,)).fetchone()
            assert updated is not None
            return _row_to_motivation(updated)

    def set_all_paused_sync(self, *, paused: bool, stream_id: str = "", actor: str = "user") -> int:
        ts = time.time()
        from_status = "active" if paused else "paused"
        to_status = "paused" if paused else "active"
        from_label = STATUS_LABELS.get(from_status, from_status)
        to_label = STATUS_LABELS.get(to_status, to_status)
        with self._operation() as conn:
            if stream_id:
                rows = conn.execute(
                    "SELECT id, title, stream_name FROM motivations WHERE status = ? AND stream_id = ?",
                    (from_status, stream_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, title, stream_name FROM motivations WHERE status = ?",
                    (from_status,),
                ).fetchall()
            for row in rows:
                conn.execute(
                    "UPDATE motivations SET status = ?, updated_at = ?, last_decayed_at = ? WHERE id = ?",
                    (to_status, ts, ts, row["id"]),
                )
                self._record_event_locked(
                    conn,
                    motivation_id=str(row["id"]),
                    motivation_title=str(row["title"]),
                    event_type=to_status,
                    actor=actor,
                    stream_name=str(row["stream_name"]),
                    detail=f"批量变更状态：{from_label} -> {to_label}",
                    now=ts,
                )
            conn.commit()
            self._refresh_cache_locked(conn)
            return len(rows)

    def delete_or_dismiss_sync(
        self,
        motivation_id: str,
        *,
        hard_delete: bool = False,
        actor: str = "user",
        note: str = "",
    ) -> bool:
        ts = time.time()
        with self._operation() as conn:
            row = conn.execute("SELECT * FROM motivations WHERE id = ?", (motivation_id,)).fetchone()
            if row is None:
                return False
            existing = _row_to_motivation(row)
            if hard_delete:
                conn.execute("DELETE FROM motivations WHERE id = ?", (motivation_id,))
                event_type = "deleted"
                detail = "已彻底删除动机" + (f"：{note.strip()}" if note.strip() else "")
            else:
                conn.execute(
                    "UPDATE motivations SET status = 'dismissed', updated_at = ? WHERE id = ?",
                    (ts, motivation_id),
                )
                event_type = "dismissed"
                detail = "已忽略动机" + (f"：{note.strip()}" if note.strip() else "")
            self._record_event_locked(
                conn,
                motivation_id=existing.id,
                motivation_title=existing.title,
                event_type=event_type,
                actor=actor,
                stream_name=existing.stream_name,
                detail=detail,
                now=ts,
            )
            conn.commit()
            self._refresh_cache_locked(conn)
            return True

    def purge_archived_sync(self, actor: str = "webui") -> int:
        ts = time.time()
        with self._operation() as conn:
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM motivations WHERE status IN ('completed', 'expired', 'dismissed')"
            ).fetchone()
            removed = int(count_row["cnt"]) if count_row is not None else 0
            if removed > 0:
                conn.execute("DELETE FROM motivations WHERE status IN ('completed', 'expired', 'dismissed')")
                self._record_event_locked(
                    conn,
                    motivation_id="system",
                    motivation_title="归档清理",
                    event_type="purged",
                    actor=actor,
                    stream_name=GLOBAL_STREAM_NAME,
                    detail=f"已清理 {removed} 条已归档动机",
                    now=ts,
                )
                conn.commit()
                self._refresh_cache_locked(conn)
            return removed

    def get_motivation_sync(self, motivation_id: str) -> Optional[Motivation]:
        with self._operation() as conn:
            row = conn.execute(
                "SELECT * FROM motivations WHERE id = ?", (motivation_id.strip(),)
            ).fetchone()
            return _row_to_motivation(row) if row is not None else None

    def count_summary_sync(self) -> Dict[str, int]:
        """使用精确 SQL COUNT 汇总仪表盘统计，避免被列表 LIMIT 截断。"""
        with self._operation() as conn:
            session_active = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM motivations WHERE scope = 'session' AND status = 'active'"
                ).fetchone()["cnt"]
            )
            global_active = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM motivations WHERE scope = 'global' AND status = 'active'"
                ).fetchone()["cnt"]
            )
            paused_total = int(
                conn.execute("SELECT COUNT(*) AS cnt FROM motivations WHERE status = 'paused'").fetchone()["cnt"]
            )
            tracked_streams = int(conn.execute("SELECT COUNT(*) AS cnt FROM session_activity").fetchone()["cnt"])
            return {
                "active_session": session_active,
                "active_global": global_active,
                "paused_total": paused_total,
                "tracked_streams": tracked_streams,
            }

    def list_motivations_sync(
        self,
        *,
        scope: Optional[str] = None,
        stream_id: Optional[str] = None,
        statuses: Optional[Sequence[str]] = None,
        limit: int = 100,
    ) -> List[Motivation]:
        clauses: List[str] = []
        params: List[Any] = []
        if scope:
            clauses.append("scope = ?")
            params.append(scope)
        if stream_id:
            clauses.append("stream_id = ?")
            params.append(stream_id)
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(statuses)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM motivations
            {where_sql}
            ORDER BY intensity DESC, urgency DESC, updated_at DESC
            LIMIT ?
        """
        params.append(max(int(limit), 1))
        with self._operation() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_motivation(row) for row in rows]

    def list_proactive_candidates_sync(
        self,
        *,
        min_intensity: float,
        min_urgency: float,
        max_proactive_count: int,
        limit: int = 50,
    ) -> List[Motivation]:
        """在 SQL 层先完成资格过滤再 LIMIT，避免低分或已达上限项占满候选窗口。"""
        with self._operation() as conn:
            rows = conn.execute(
                """
                SELECT * FROM motivations
                WHERE scope = 'session'
                  AND status = 'active'
                  AND proactive_ready = 1
                  AND intensity >= ?
                  AND urgency >= ?
                  AND proactive_count < ?
                ORDER BY (intensity * 0.6 + urgency * 0.4) DESC, updated_at DESC
                LIMIT ?
                """,
                (min_intensity, min_urgency, max_proactive_count, max(int(limit), 1)),
            ).fetchall()
            return [_row_to_motivation(row) for row in rows]

    def list_synthesis_sources_sync(
        self,
        *,
        since_ts: float,
        exclude_private: bool,
        limit: int = 24,
    ) -> List[Motivation]:
        """在 SQL 层按时间窗口与隐私策略筛选全局归纳素材。"""
        clauses = [
            "scope = 'session'",
            "status IN ('active', 'completed')",
            "updated_at >= ?",
        ]
        params: List[Any] = [since_ts]
        if exclude_private:
            clauses.append("chat_type != 'private'")
        params.append(max(int(limit), 1))
        sql = f"""
            SELECT * FROM motivations
            WHERE {' AND '.join(clauses)}
            ORDER BY updated_at DESC, intensity DESC
            LIMIT ?
        """
        with self._operation() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_motivation(row) for row in rows]

    def list_events_sync(self, limit: int = 40) -> List[MotivationEvent]:
        with self._operation() as conn:
            rows = conn.execute(
                "SELECT * FROM motivation_events ORDER BY id DESC LIMIT ?",
                (max(int(limit), 1),),
            ).fetchall()
            return [_row_to_event(row) for row in rows]

    def record_incoming_message_sync(
        self,
        *,
        stream_id: str,
        stream_name: str,
        chat_type: str,
        platform: str = "",
        now: Optional[float] = None,
    ) -> SessionActivity:
        ts = time.time() if now is None else float(now)
        with self._operation() as conn:
            conn.execute(
                """
                INSERT INTO session_activity (
                    stream_id, stream_name, chat_type, platform,
                    pending_message_count, last_message_at, last_bot_message_at,
                    last_extracted_at, last_proactive_at
                ) VALUES (?, ?, ?, ?, 1, ?, 0, 0, 0)
                ON CONFLICT(stream_id) DO UPDATE SET
                    stream_name = excluded.stream_name,
                    chat_type = excluded.chat_type,
                    platform = CASE WHEN excluded.platform != '' THEN excluded.platform ELSE session_activity.platform END,
                    pending_message_count = session_activity.pending_message_count + 1,
                    last_message_at = MAX(session_activity.last_message_at, excluded.last_message_at)
                """,
                (stream_id, stream_name, chat_type, platform, ts),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM session_activity WHERE stream_id = ?", (stream_id,)).fetchone()
            assert row is not None
            return _row_to_activity(row)

    def seed_session_activity_sync(
        self,
        *,
        stream_id: str,
        stream_name: str,
        chat_type: str,
        platform: str = "",
        last_message_at: float = 0.0,
    ) -> SessionActivity:
        """为目标会话补齐元数据与初始活跃时间，不覆盖已有实时消息计数与更新时间戳。"""
        with self._operation() as conn:
            conn.execute(
                """
                INSERT INTO session_activity (
                    stream_id, stream_name, chat_type, platform,
                    pending_message_count, last_message_at, last_bot_message_at,
                    last_extracted_at, last_proactive_at
                ) VALUES (?, ?, ?, ?, 0, ?, 0, 0, 0)
                ON CONFLICT(stream_id) DO UPDATE SET
                    stream_name = excluded.stream_name,
                    chat_type = excluded.chat_type,
                    platform = CASE WHEN excluded.platform != '' THEN excluded.platform ELSE session_activity.platform END,
                    last_message_at = CASE
                        WHEN session_activity.last_message_at <= 0 THEN excluded.last_message_at
                        ELSE session_activity.last_message_at
                    END
                """,
                (stream_id, stream_name, chat_type, platform, max(0.0, float(last_message_at))),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM session_activity WHERE stream_id = ?", (stream_id,)).fetchone()
            assert row is not None
            return _row_to_activity(row)

    def record_bot_send_sync(
        self,
        *,
        stream_id: str,
        stream_name: str = "",
        chat_type: str = "group",
        platform: str = "",
        now: Optional[float] = None,
    ) -> None:
        ts = time.time() if now is None else float(now)
        with self._operation() as conn:
            existing = conn.execute("SELECT stream_id FROM session_activity WHERE stream_id = ?", (stream_id,)).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO session_activity (
                        stream_id, stream_name, chat_type, platform,
                        pending_message_count, last_message_at, last_bot_message_at,
                        last_extracted_at, last_proactive_at
                    ) VALUES (?, ?, ?, ?, 0, 0, ?, 0, 0)
                    """,
                    (stream_id, stream_name or "未知会话", chat_type, platform, ts),
                )
            else:
                conn.execute(
                    "UPDATE session_activity SET last_bot_message_at = MAX(last_bot_message_at, ?) WHERE stream_id = ?",
                    (ts, stream_id),
                )
            conn.commit()

    def _consume_pending_locked(
        self,
        conn: sqlite3.Connection,
        *,
        stream_id: str,
        consumed_count: int,
        now: float,
    ) -> None:
        conn.execute(
            """
            UPDATE session_activity
            SET pending_message_count = MAX(0, pending_message_count - ?),
                last_extracted_at = ?
            WHERE stream_id = ?
            """,
            (max(0, int(consumed_count)), now, stream_id),
        )

    def consume_pending_messages_sync(
        self,
        stream_id: str,
        consumed_count: int,
        *,
        now: Optional[float] = None,
    ) -> None:
        ts = time.time() if now is None else float(now)
        with self._operation() as conn:
            self._consume_pending_locked(conn, stream_id=stream_id, consumed_count=consumed_count, now=ts)
            conn.commit()

    def mark_extracted_sync(self, stream_id: str, *, now: Optional[float] = None) -> None:
        ts = time.time() if now is None else float(now)
        with self._operation() as conn:
            conn.execute(
                """
                UPDATE session_activity
                SET pending_message_count = 0, last_extracted_at = ?
                WHERE stream_id = ?
                """,
                (ts, stream_id),
            )
            conn.commit()

    def record_proactive_trigger_sync(
        self,
        *,
        motivation_id: str,
        stream_id: str,
        actor: str = "scheduler",
        detail: str = "",
        now: Optional[float] = None,
    ) -> Optional[Motivation]:
        ts = time.time() if now is None else float(now)
        with self._operation() as conn:
            row = conn.execute("SELECT * FROM motivations WHERE id = ?", (motivation_id,)).fetchone()
            if row is None:
                return None
            existing = _row_to_motivation(row)
            conn.execute(
                """
                UPDATE motivations
                SET proactive_count = proactive_count + 1,
                    last_proactive_at = ?,
                    urgency = MAX(0.1, urgency - 0.15),
                    updated_at = ?
                WHERE id = ?
                """,
                (ts, ts, motivation_id),
            )
            conn.execute(
                "UPDATE session_activity SET last_proactive_at = ? WHERE stream_id = ?",
                (ts, stream_id),
            )
            self._record_event_locked(
                conn,
                motivation_id=existing.id,
                motivation_title=existing.title,
                event_type="proactive_triggered",
                actor=actor,
                stream_name=existing.stream_name,
                detail=detail or "已向 Maisaka 投递主动唤醒任务",
                now=ts,
            )
            conn.commit()
            self._refresh_cache_locked(conn)
            updated = conn.execute("SELECT * FROM motivations WHERE id = ?", (motivation_id,)).fetchone()
            assert updated is not None
            return _row_to_motivation(updated)

    def get_session_activity_sync(self, stream_id: str) -> Optional[SessionActivity]:
        with self._operation() as conn:
            row = conn.execute(
                "SELECT * FROM session_activity WHERE stream_id = ?", (stream_id,)
            ).fetchone()
            return _row_to_activity(row) if row is not None else None

    def get_session_activities_by_ids_sync(self, stream_ids: Sequence[str]) -> Dict[str, SessionActivity]:
        unique_ids = list({sid for sid in stream_ids if sid})
        if not unique_ids:
            return {}
        placeholders = ", ".join("?" for _ in unique_ids)
        with self._operation() as conn:
            rows = conn.execute(
                f"SELECT * FROM session_activity WHERE stream_id IN ({placeholders})",
                unique_ids,
            ).fetchall()
            return {str(row["stream_id"]): _row_to_activity(row) for row in rows}

    def list_session_activities_sync(self, limit: int = 50) -> List[SessionActivity]:
        with self._operation() as conn:
            rows = conn.execute(
                "SELECT * FROM session_activity ORDER BY last_message_at DESC LIMIT ?",
                (max(int(limit), 1),),
            ).fetchall()
            return [_row_to_activity(row) for row in rows]

    def count_today_proactive_triggers_sync(self, now: Optional[float] = None) -> int:
        ts = time.time() if now is None else float(now)
        dt = datetime.datetime.fromtimestamp(ts)
        day_start = datetime.datetime(dt.year, dt.month, dt.day).timestamp()
        with self._operation() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM motivation_events
                WHERE event_type = 'proactive_triggered' AND created_at >= ?
                """,
                (day_start,),
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0

    def apply_decay_and_expire_sync(
        self,
        *,
        decay_per_hour: float,
        expire_intensity_threshold: float,
        now: Optional[float] = None,
    ) -> Dict[str, int]:
        """按每条动机自身的 last_decayed_at 独立计算衰减，避免全局水位污染新建记录。"""
        ts = time.time() if now is None else float(now)
        decayed_count = 0
        expired_count = 0
        rate = max(0.0, decay_per_hour)
        with self._operation() as conn:
            rows = conn.execute("SELECT * FROM motivations WHERE status = 'active'").fetchall()
            for row in rows:
                item = _row_to_motivation(row)
                if item.expires_at > 0 and ts >= item.expires_at:
                    conn.execute(
                        "UPDATE motivations SET status = 'expired', updated_at = ? WHERE id = ?",
                        (ts, item.id),
                    )
                    self._record_event_locked(
                        conn,
                        motivation_id=item.id,
                        motivation_title=item.title,
                        event_type="expired",
                        actor="scheduler",
                        stream_name=item.stream_name,
                        detail="达到存活期限，已自动归档",
                        now=ts,
                    )
                    expired_count += 1
                    continue

                anchor = max(item.last_decayed_at, item.last_reinforced_at, item.created_at)
                elapsed_hours = max(0.0, (ts - anchor) / 3600.0)
                if elapsed_hours < 0.01 or rate <= 0.0:
                    continue

                decay_amount = elapsed_hours * rate
                new_intensity = clamp_unit(item.intensity - decay_amount, 0.0)
                if new_intensity <= expire_intensity_threshold:
                    conn.execute(
                        """
                        UPDATE motivations
                        SET intensity = ?, status = 'expired', updated_at = ?, last_decayed_at = ?
                        WHERE id = ?
                        """,
                        (new_intensity, ts, ts, item.id),
                    )
                    self._record_event_locked(
                        conn,
                        motivation_id=item.id,
                        motivation_title=item.title,
                        event_type="expired",
                        actor="scheduler",
                        stream_name=item.stream_name,
                        detail=f"动机强度自然衰减至 {int(round(new_intensity * 100))}%，已自动归档",
                        now=ts,
                    )
                    expired_count += 1
                else:
                    conn.execute(
                        "UPDATE motivations SET intensity = ?, updated_at = ?, last_decayed_at = ? WHERE id = ?",
                        (new_intensity, ts, ts, item.id),
                    )
                    decayed_count += 1

            conn.commit()
            self._refresh_cache_locked(conn)
        return {"decayed": decayed_count, "expired": expired_count}

    # ===== Async 包装（避免阻塞事件循环） =====

    async def async_init(self) -> None:
        await asyncio.to_thread(self.init_sync)

    async def async_close(self, timeout_seconds: float = 10.0) -> None:
        await asyncio.to_thread(self.close_sync, timeout_seconds)

    async def async_get_meta(self, key: str, default: str = "") -> str:
        return await asyncio.to_thread(self.get_meta_sync, key, default)

    async def async_set_meta(self, key: str, value: str) -> None:
        await asyncio.to_thread(self.set_meta_sync, key, value)

    async def async_find_similar_active(
        self,
        *,
        scope: str,
        stream_id: str,
        title: str,
        content: str,
        threshold: float = 0.58,
    ) -> Optional[Motivation]:
        return await asyncio.to_thread(
            self.find_similar_active_sync,
            scope=scope,
            stream_id=stream_id,
            title=title,
            content=content,
            threshold=threshold,
        )

    async def async_create(self, **kwargs: Any) -> Motivation:
        return await asyncio.to_thread(self.create_sync, **kwargs)

    async def async_reinforce(self, motivation_id: str, **kwargs: Any) -> Optional[Motivation]:
        return await asyncio.to_thread(self.reinforce_sync, motivation_id, **kwargs)

    async def async_apply_extraction_batch(self, **kwargs: Any) -> ExtractionOutcome:
        return await asyncio.to_thread(self.apply_extraction_batch_sync, **kwargs)

    async def async_update(self, motivation_id: str, **kwargs: Any) -> Optional[Motivation]:
        return await asyncio.to_thread(self.update_sync, motivation_id, **kwargs)

    async def async_set_status(self, motivation_id: str, status: str, **kwargs: Any) -> Optional[Motivation]:
        return await asyncio.to_thread(self.set_status_sync, motivation_id, status, **kwargs)

    async def async_recall_motivation(self, motivation_id: str, **kwargs: Any) -> Optional[Motivation]:
        return await asyncio.to_thread(self.recall_motivation_sync, motivation_id, **kwargs)

    async def async_set_all_paused(self, *, paused: bool, stream_id: str = "", actor: str = "user") -> int:
        return await asyncio.to_thread(self.set_all_paused_sync, paused=paused, stream_id=stream_id, actor=actor)

    async def async_delete_or_dismiss(self, motivation_id: str, **kwargs: Any) -> bool:
        return await asyncio.to_thread(self.delete_or_dismiss_sync, motivation_id, **kwargs)

    async def async_purge_archived(self, actor: str = "webui") -> int:
        return await asyncio.to_thread(self.purge_archived_sync, actor)

    async def async_get_motivation(self, motivation_id: str) -> Optional[Motivation]:
        return await asyncio.to_thread(self.get_motivation_sync, motivation_id)

    async def async_count_summary(self) -> Dict[str, int]:
        return await asyncio.to_thread(self.count_summary_sync)

    async def async_list_motivations(self, **kwargs: Any) -> List[Motivation]:
        return await asyncio.to_thread(self.list_motivations_sync, **kwargs)

    async def async_list_proactive_candidates(
        self,
        *,
        min_intensity: float,
        min_urgency: float,
        max_proactive_count: int,
        limit: int = 50,
    ) -> List[Motivation]:
        return await asyncio.to_thread(
            self.list_proactive_candidates_sync,
            min_intensity=min_intensity,
            min_urgency=min_urgency,
            max_proactive_count=max_proactive_count,
            limit=limit,
        )

    async def async_list_synthesis_sources(
        self,
        *,
        since_ts: float,
        exclude_private: bool,
        limit: int = 24,
    ) -> List[Motivation]:
        return await asyncio.to_thread(
            self.list_synthesis_sources_sync,
            since_ts=since_ts,
            exclude_private=exclude_private,
            limit=limit,
        )

    async def async_list_events(self, limit: int = 40) -> List[MotivationEvent]:
        return await asyncio.to_thread(self.list_events_sync, limit)

    async def async_record_incoming_message(self, **kwargs: Any) -> SessionActivity:
        return await asyncio.to_thread(self.record_incoming_message_sync, **kwargs)

    async def async_seed_session_activity(self, **kwargs: Any) -> SessionActivity:
        return await asyncio.to_thread(self.seed_session_activity_sync, **kwargs)

    async def async_record_bot_send(self, **kwargs: Any) -> None:
        await asyncio.to_thread(self.record_bot_send_sync, **kwargs)

    async def async_consume_pending_messages(
        self,
        stream_id: str,
        consumed_count: int,
        *,
        now: Optional[float] = None,
    ) -> None:
        await asyncio.to_thread(self.consume_pending_messages_sync, stream_id, consumed_count, now=now)

    async def async_mark_extracted(self, stream_id: str, *, now: Optional[float] = None) -> None:
        await asyncio.to_thread(self.mark_extracted_sync, stream_id, now=now)

    async def async_record_proactive_trigger(self, **kwargs: Any) -> Optional[Motivation]:
        return await asyncio.to_thread(self.record_proactive_trigger_sync, **kwargs)

    async def async_get_session_activity(self, stream_id: str) -> Optional[SessionActivity]:
        return await asyncio.to_thread(self.get_session_activity_sync, stream_id)

    async def async_get_session_activities_by_ids(self, stream_ids: Sequence[str]) -> Dict[str, SessionActivity]:
        return await asyncio.to_thread(self.get_session_activities_by_ids_sync, stream_ids)

    async def async_list_session_activities(self, limit: int = 50) -> List[SessionActivity]:
        return await asyncio.to_thread(self.list_session_activities_sync, limit)

    async def async_count_today_proactive_triggers(self, now: Optional[float] = None) -> int:
        return await asyncio.to_thread(self.count_today_proactive_triggers_sync, now)

    async def async_apply_decay_and_expire(self, **kwargs: Any) -> Dict[str, int]:
        return await asyncio.to_thread(self.apply_decay_and_expire_sync, **kwargs)
