"""审计日志：记录"谁、以什么身份、问了什么、命中了哪些文档、为什么被拒"。

三条原则：
1. **只记元数据，不记正文**。审计表如果存原文，它自己就变成了第二个知识库，
   还得再给它做一套权限；所以这里只留文档名、章节、密级、块数、判定结果。
2. **追加写 + 进程内锁**。单机 demo 用 JSONL：可人读、可 grep、可导入 ELK/Loki；
   多实例部署时换成集中式日志管道即可，接口不变。
3. **写失败不影响主流程**。审计是旁路：落盘异常只打 warning，绝不让一次提问 500。

合规参照：T/ISC 0101—2026 要求知识库留痕「访问主体、访问对象、访问结果」，
并支持按主体追溯；这也是 ``GET /api/audit`` 只给管理员、且默认只返回最近 N 条的原因。
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger("rag.audit")


class AuditLog:
    """JSONL 审计表。一条访问一行，按时间追加。"""

    def __init__(self, path: Path, max_records_read: int = 2000) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_records_read = max_records_read
        self._lock = threading.Lock()

    # ---------------- 写入 ----------------
    def record(
        self,
        *,
        action: str,
        user: dict[str, Any],
        question: str = "",
        standalone: str = "",
        retrieved: Iterable[dict[str, Any]] = (),
        blocked_candidates: int = 0,
        refused: bool = False,
        refusal_reason: str = "",
        latency_ms: float = 0.0,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "audit_id": uuid.uuid4().hex[:16],
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "action": action,
            "user_id": user.get("user_id", ""),
            "user_name": user.get("name", ""),
            "department": user.get("department", ""),
            "roles": list(user.get("roles") or []),
            "clearance": user.get("clearance", ""),
            "question": question,
            "standalone": standalone,
            # 只留"文档 + 章节 + 密级"，不留 chunk 正文
            "retrieved": [
                {
                    "source": item.get("source", ""),
                    "section": item.get("section", ""),
                    "classification": item.get("classification", ""),
                }
                for item in retrieved
            ],
            "blocked_candidates": blocked_candidates,
            "refused": refused,
            "refusal_reason": refusal_reason,
            "latency_ms": latency_ms,
        }
        if extra:
            entry.update(extra)
        try:
            line = json.dumps(entry, ensure_ascii=False)
            with self._lock:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except OSError as exc:  # 旁路失败不能影响问答
            logger.warning("审计写入失败：%s", exc)
        return entry

    # ---------------- 查询 ----------------
    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                text = line.strip()
                if not text:
                    continue
                try:
                    records.append(json.loads(text))
                except json.JSONDecodeError:
                    continue
        return records[-self.max_records_read:]

    def recent(self, limit: int = 50, user_id: str | None = None) -> list[dict[str, Any]]:
        """最近 N 条（新→旧）。``user_id`` 用于按主体追溯。"""
        records = self._load()
        if user_id:
            records = [r for r in records if r.get("user_id") == user_id]
        return list(reversed(records[-limit:]))

    def stats(self) -> dict[str, Any]:
        """给管理员看的总览：总访问量、拒答数、被权限拦下的次数。"""
        records = self._load()
        denied = [r for r in records if r.get("refusal_reason") == "no_permission"]
        users: dict[str, int] = {}
        for record in records:
            key = str(record.get("user_name") or record.get("user_id") or "unknown")
            users[key] = users.get(key, 0) + 1
        return {
            "records": len(records),
            "denied": len(denied),
            "refused": sum(1 for r in records if r.get("refused")),
            "by_user": users,
        }
