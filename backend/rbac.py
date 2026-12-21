"""权限模型：双层密级 + 文档级 ACL + 服务端预过滤。

为什么"在检索之后过滤"是错的：向量召回与 BM25 召回会先把越权文档放进候选池，
一旦它出现在上下文里，模型就可能把它复述出来——越权内容已经泄露给模型和用户了。
所以本模块的产物是**可见文档白名单**，在向量库和 BM25 两侧同时下推，越权文档
根本不会进入候选池，更不会进入 prompt。

三层判定（缺一不可）：
1. 密级：用户 clearance >= 文档 classification。public < internal < confidential < secret。
   这是"最小访问原则"里的硬门槛——部门对得上、角色也对得上，密级不够照样读不到。
2. ACL：文档可限定部门 / 角色 / 群组，三者任一匹配即放行；三个都留空表示"受密级约束的全员可读"。
3. 兜底：系统身份（评测 / 运维）跳过过滤，其余任何调用方都必须带着用户走 1、2 两步。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from langchain_core.documents import Document

# 密级从低到高。顺序即权限大小，比较一律走 level 整数，避免字符串比较出错
CLEARANCE_ORDER: tuple[str, ...] = ("public", "internal", "confidential", "secret")
CLEARANCE_LABEL: dict[str, str] = {
    "public": "公开",
    "internal": "内部",
    "confidential": "机密",
    "secret": "绝密",
}

# 前置元数据里多个取值用逗号 / 顿号 / 竖线分隔，统一拆开
_LIST_SPLIT_RE = re.compile(r"[,，、|;；\s]+")


def clearance_level(name: str) -> int:
    """密级名 → 等级；未知密级按最高处理（宁可多拒，不可多放）。"""
    key = (name or "").strip().lower()
    return CLEARANCE_ORDER.index(key) if key in CLEARANCE_ORDER else len(CLEARANCE_ORDER) - 1


def clearance_label(name: str) -> str:
    return CLEARANCE_LABEL.get((name or "").strip().lower(), name or "未知")


def split_list(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """把 ``人力资源部, 财务部`` 这类前置元数据拆成元组。"""
    if raw is None:
        return ()
    if not isinstance(raw, str):
        return tuple(str(item).strip() for item in raw if str(item).strip())
    return tuple(token for token in _LIST_SPLIT_RE.split(raw.strip()) if token)


@dataclass(frozen=True)
class User:
    """一条身份记录。口令不在这个对象里——它只存在于 auth 的口令表。"""

    user_id: str
    name: str
    department: str
    title: str
    roles: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    clearance: str = "public"

    @property
    def level(self) -> int:
        return clearance_level(self.clearance)

    @property
    def is_superuser(self) -> bool:
        return "*" in self.roles

    def has_role(self, *roles: str) -> bool:
        return self.is_superuser or bool(set(roles) & set(self.roles))

    def describe(self) -> dict[str, Any]:
        """给前端 / 审计用的身份快照（不含任何凭证）。"""
        return {
            "user_id": self.user_id,
            "name": self.name,
            "department": self.department,
            "title": self.title,
            "roles": list(self.roles),
            "groups": list(self.groups),
            "clearance": self.clearance,
            "clearance_label": clearance_label(self.clearance),
            "clearance_level": self.level,
        }


@dataclass(frozen=True)
class DocPolicy:
    """文档级访问策略，来源是该文档的前置元数据。"""

    source_file: str
    department: str = "通用"
    classification: str = "internal"
    allowed_departments: tuple[str, ...] = ()
    allowed_roles: tuple[str, ...] = ()
    allowed_groups: tuple[str, ...] = ()

    @property
    def level(self) -> int:
        return clearance_level(self.classification)

    @property
    def acl_open(self) -> bool:
        """三个 ACL 维度都留空 = 只受密级约束。"""
        return not (self.allowed_departments or self.allowed_roles or self.allowed_groups)

    def describe(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "department": self.department,
            "classification": self.classification,
            "classification_label": clearance_label(self.classification),
            "classification_level": self.level,
            "allowed_departments": list(self.allowed_departments),
            "allowed_roles": list(self.allowed_roles),
            "allowed_groups": list(self.allowed_groups),
        }


# 评测与运维使用的系统身份：不参与密级/ACL 判定，只用于"知识库自身指标"的测量
SUPERUSER = User(
    user_id="system",
    name="系统（评测）",
    department="全部",
    title="系统身份",
    roles=("*",),
    groups=("*",),
    clearance="secret",
)


def check_read(user: User, policy: DocPolicy) -> str | None:
    """返回 None 表示可读；否则返回被拒原因（clearance / acl），用于审计与解释。"""
    if user.is_superuser:
        return None
    if policy.level > user.level:
        return "clearance"
    if policy.acl_open:
        return None
    if user.department in policy.allowed_departments:
        return None
    if set(policy.allowed_roles) & set(user.roles):
        return None
    if set(policy.allowed_groups) & set(user.groups):
        return None
    return "acl"


def can_read(user: User, policy: DocPolicy) -> bool:
    return check_read(user, policy) is None


class ACLRegistry:
    """文档级策略表：由知识块元数据聚合而来，检索前用它算可见白名单。"""

    def __init__(self, policies: dict[str, DocPolicy] | None = None) -> None:
        self._policies: dict[str, DocPolicy] = policies or {}

    # ---------------- 构建 ----------------
    @classmethod
    def from_chunks(cls, chunks: Iterable[Document]) -> "ACLRegistry":
        """同一文件的所有块共享文件级策略，这里按 source_file 去重取第一份。"""
        policies: dict[str, DocPolicy] = {}
        for chunk in chunks:
            meta = chunk.metadata or {}
            source = str(meta.get("source_file", ""))
            if not source or source in policies:
                continue
            policies[source] = DocPolicy(
                source_file=source,
                department=str(meta.get("department", "通用")),
                classification=str(meta.get("classification", "internal")),
                allowed_departments=split_list(meta.get("allowed_departments")),
                allowed_roles=split_list(meta.get("allowed_roles")),
                allowed_groups=split_list(meta.get("allowed_groups")),
            )
        return cls(policies)

    def update(self, chunks: Iterable[Document]) -> None:
        """增量索引后局部更新（上传新文件时不必重建全表）。"""
        for source, policy in ACLRegistry.from_chunks(chunks)._policies.items():
            self._policies[source] = policy

    def remove(self, source_file: str) -> None:
        self._policies.pop(source_file, None)

    # ---------------- 查询 ----------------
    @property
    def policies(self) -> dict[str, DocPolicy]:
        return dict(self._policies)

    def policy(self, source_file: str) -> DocPolicy | None:
        return self._policies.get(source_file)

    def allowed_sources(self, user: User) -> set[str] | None:
        """可见文档白名单；``None`` 表示不过滤（仅系统身份）。"""
        if user.is_superuser:
            return None
        return {source for source, policy in self._policies.items() if can_read(user, policy)}

    def visible_documents(self, user: User) -> list[dict[str, Any]]:
        """给前端"知识库文档"列表：只列该身份有权访问的文档。"""
        return [
            policy.describe()
            for policy in sorted(self._policies.values(), key=lambda p: p.source_file)
            if can_read(user, policy)
        ]

    def denied_documents(self, user: User) -> list[str]:
        """列出被拒文档名（只用于审计计数，不给终端用户展示，避免泄露文档存在性）。"""
        return [source for source, policy in self._policies.items() if not can_read(user, policy)]

    def stats(self) -> dict[str, Any]:
        by_level: dict[str, int] = {}
        for policy in self._policies.values():
            by_level[policy.classification] = by_level.get(policy.classification, 0) + 1
        return {"documents": len(self._policies), "by_classification": by_level}
