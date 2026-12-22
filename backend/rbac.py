"""权限模型：双层密级 + 文档级 ACL + 服务端预过滤。

检索之后再过滤挡不住泄漏：越权文档此时已经进了候选池和上下文，模型可能复述出来。
所以本模块的产物是可见文档白名单，在向量库和 BM25 两侧同时下推，越权文档不进入
候选池，也不进入 prompt。

判定分三步：
1. 密级：用户 clearance >= 文档 classification，public < internal < confidential < secret。
   这是硬门槛，部门、角色都对得上，密级不够照样读不到。
2. ACL：文档可限定部门 / 角色 / 群组，三者任一匹配即放行。三个都留空时，internal 及以下
   按受密级约束的全员可读处理，confidential 及以上视为未配置（零召回，见 validate_acl）。
3. 兜底：系统身份（评测 / 运维）跳过过滤，其余调用方都必须带用户走前两步。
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

# 从这个密级起，文档必须显式声明可读范围（ACL 全空不再视为"全员可读"）。
# 原因是默认开放的方向最危险：confidential 文档忘了配 ACL，同级部门就会全员可见。
REQUIRE_ACL_LEVEL: int = CLEARANCE_ORDER.index("confidential")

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
        """三个 ACL 维度都留空；是否放行由 check_read 按密级决定（高密级视为未配置）。"""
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
    """返回 None 表示可读；否则返回被拒原因（clearance / acl / unconfigured），用于审计与解释。"""
    if user.is_superuser:
        return None
    if policy.level > user.level:
        return "clearance"
    if policy.acl_open:
        # 高密级但没写 ACL：按 fail-closed 处理，宁可零召回也不默认全员可读
        return "unconfigured" if policy.level >= REQUIRE_ACL_LEVEL else None
    if user.department in policy.allowed_departments:
        return None
    if set(policy.allowed_roles) & set(user.roles):
        return None
    if set(policy.allowed_groups) & set(user.groups):
        return None
    return "acl"


def can_read(user: User, policy: DocPolicy) -> bool:
    return check_read(user, policy) is None


def validate_acl(meta: dict[str, Any]) -> str | None:
    """上传前校验：高密级文档必须显式声明可读范围，否则拒绝入库。

    返回 None 表示通过，否则返回可直接展示给用户的错误说明。
    存量文档不阻断索引（避免一份坏文档拖垮整个知识库），由 check_read 按 fail-closed
    判定为零召回，并在启动日志与 /api/health 里告警。
    """
    classification = str(meta.get("classification", "internal"))
    if clearance_level(classification) < REQUIRE_ACL_LEVEL:
        return None
    if (
        split_list(meta.get("allowed_departments"))
        or split_list(meta.get("allowed_roles"))
        or split_list(meta.get("allowed_groups"))
    ):
        return None
    return (
        f"文档密级为 {classification}（{clearance_label(classification)}），"
        "但未声明 allowed_departments / allowed_roles / allowed_groups。"
        "高密级文档必须显式指定可读范围，否则等于对同级所有部门开放。"
    )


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

    def policy_for(self, source_file: str) -> DocPolicy | None:
        """按文件名取策略；不存在返回 None（调用方统一按"无权访问"处理）。"""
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
        return {
            "documents": len(self._policies),
            "by_classification": by_level,
            # 高密级但漏配 ACL 的文档数：>0 说明有人写了机密文档却忘了指定可读范围
            "unconfigured": len(self.unconfigured()),
        }

    def unconfigured(self) -> list[str]:
        """高密级但没声明任何可读范围的文档（启动告警与排查用）。"""
        return [
            source
            for source, policy in self._policies.items()
            if policy.acl_open and policy.level >= REQUIRE_ACL_LEVEL
        ]
