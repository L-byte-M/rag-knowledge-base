"""会话记忆：只做「短期、可过期、进程内」的对话记忆。

明确不做长期记忆（不落库、不做用户画像、不跨会话召回），理由见 README：
制度类知识库的唯一事实来源是文档本身，把聊天历史长期留着只会带来
"用三个月前的回答覆盖今天最新制度"的风险，收益远小于成本。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class Turn:
    """一轮问答。``standalone`` 是改写后的独立问题，用于后续轮次的指代消解。"""

    question: str
    standalone: str
    answer: str
    ts: float = field(default_factory=time.time)


@dataclass
class Session:
    turns: list[Turn] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    rewrites: int = 0


class SessionMemory:
    """进程内会话表 + 滑动窗口 + 空闲过期。

    并发安全：FastAPI 的同步端点跑在线程池里，因此用一个粗粒度锁保护字典。
    当前规模（单机 demo）下锁竞争可以忽略；要多进程部署需换成 Redis。
    """

    def __init__(self, max_turns: int = 6, ttl_minutes: int = 60) -> None:
        self.max_turns = max_turns
        self.ttl_seconds = ttl_minutes * 60
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    # ---------------- 内部工具 ----------------
    def _purge_expired(self, now: float) -> int:
        expired = [sid for sid, s in self._sessions.items() if now - s.last_active > self.ttl_seconds]
        for sid in expired:
            self._sessions.pop(sid, None)
        return len(expired)

    def _get_or_create(self, session_id: str, now: float) -> Session:
        session = self._sessions.get(session_id)
        if session is None:
            session = Session()
            self._sessions[session_id] = session
        return session

    # ---------------- 对外接口 ----------------
    def history(self, session_id: str) -> list[Turn]:
        """返回该会话的最近 ``max_turns`` 轮（旧→新）。"""
        with self._lock:
            now = time.time()
            self._purge_expired(now)
            session = self._sessions.get(session_id)
            if session is None:
                return []
            session.last_active = now
            return list(session.turns[-self.max_turns:])

    def append(self, session_id: str, question: str, standalone: str, answer: str, rewritten: bool) -> None:
        with self._lock:
            now = time.time()
            session = self._get_or_create(session_id, now)
            session.turns.append(Turn(question=question, standalone=standalone, answer=answer))
            session.turns = session.turns[-self.max_turns:]
            session.last_active = now
            if rewritten:
                session.rewrites += 1

    def reset(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._purge_expired(time.time())
            return {
                "active_sessions": len(self._sessions),
                "total_turns": sum(len(s.turns) for s in self._sessions.values()),
            }
