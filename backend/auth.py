"""认证：演示账号表 + PBKDF2 口令校验 + HMAC 签名令牌。

为什么不用 JWT 库：本项目只需要"签发 / 校验 / 过期"三个动作，用 hmac + base64url
二十行就能写完，还少一个依赖；签名内容与 JWT 的 payload 等价（sub / exp / jti）。

三个安全细节：
1. 仓库里不存明文口令，只存 PBKDF2-SHA256（12 万轮）结果与盐；演示口令写在 README 里，
   仅供本地体验，真实部署应接企业 SSO / LDAP。
2. 令牌是**自校验**的：服务端只验签名与过期时间，无需查会话表；代价是无法主动吊销，
   所以 TTL 默认 8 小时（AUTH_TOKEN_TTL_MINUTES 可调）。
3. 签名密钥从不入库：取 AUTH_SECRET，未配置时退化为进程内随机密钥（重启即全端下线）。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
import uuid
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, status

from rbac import User, clearance_label

logger = logging.getLogger("rag.auth")

_ITERATIONS = 120_000
# 延迟读取：签名密钥与 TTL 在首次签发/校验时才读环境变量，
# 避免"模块 import 早于 config 加载 .env"导致的偶发随机密钥（重启后令牌无故失效）


def _token_ttl_seconds() -> int:
    return int(os.getenv("AUTH_TOKEN_TTL_MINUTES", "480") or 480) * 60


@dataclass(frozen=True)
class _Account:
    user: User
    salt: str
    password_hash: str


# 演示口令（本地体验用，见 README「演示身份」）：zs@2026 / ls@2026 / ww@2026 / zl@2026 / sq@2026
_ACCOUNTS: dict[str, _Account] = {
    "zhangsan": _Account(
        user=User(
            user_id="zhangsan",
            name="张三",
            department="产品部",
            title="产品经理",
            roles=("employee", "product"),
            groups=("产品委员会",),
            clearance="internal",
        ),
        salt="xinglan:zhangsan:v1",
        password_hash="6d7067bcb20a025d2ed24e9001d8da7f1f2667e3528c3eb283e70a04be1147c8",
    ),
    "lisi": _Account(
        user=User(
            user_id="lisi",
            name="李四",
            department="人力资源部",
            title="HR 专员",
            roles=("employee", "hr", "editor"),
            groups=("薪酬委员会",),
            clearance="confidential",
        ),
        salt="xinglan:lisi:v1",
        password_hash="f989839bf4a1c52d1aa93536309bfd0e56f944c52c88770282db23a0895f5fec",
    ),
    "wangwu": _Account(
        user=User(
            user_id="wangwu",
            name="王五",
            department="财务部",
            title="财务分析师",
            roles=("employee", "finance"),
            groups=("预算小组",),
            clearance="confidential",
        ),
        salt="xinglan:wangwu:v1",
        password_hash="8508f3f8ccf96fe5c46cc734d2866c30f414c8b78f38fa6ad82857bcebb90714",
    ),
    "zhaoliu": _Account(
        user=User(
            user_id="zhaoliu",
            name="赵六",
            department="外部供应商",
            title="外包访客",
            roles=("guest",),
            groups=(),
            clearance="public",
        ),
        salt="xinglan:zhaoliu:v1",
        password_hash="a7b853b7b39ef94af9100f774b2afc4d5c20b1d640f0218c52db53703c1b877c",
    ),
    "sunqi": _Account(
        user=User(
            user_id="sunqi",
            name="孙七",
            department="总裁办",
            title="IT 管理员",
            roles=("it_admin", "exec"),
            groups=("安全应急组", "并购项目组"),
            clearance="secret",
        ),
        salt="xinglan:sunqi:v1",
        password_hash="9306e213a55589c825f307f6b24d8f6a9a67d04b3d3fd37734344fe6776d01af",
    ),
}

_SECRET_CACHE: bytes | None = None


def _secret() -> bytes:
    """签名密钥：取 AUTH_SECRET，未配置时退化为进程内随机密钥（仅演示可接受）。"""
    global _SECRET_CACHE
    if _SECRET_CACHE is None:
        raw = (os.getenv("AUTH_SECRET") or "").strip()
        if raw:
            _SECRET_CACHE = raw.encode()
        else:
            _SECRET_CACHE = secrets.token_bytes(32)
            logger.warning("未配置 AUTH_SECRET：使用进程内随机密钥，服务重启后所有令牌失效")
    return _SECRET_CACHE


# ==================== 口令 ====================
def verify_password(username: str, password: str) -> User | None:
    """校验口令，成功返回身份；用户不存在与口令错误返回同一个 None（不泄露账号是否存在）。"""
    account = _ACCOUNTS.get(username.strip().lower())
    if account is None:
        return None
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), account.salt.encode(), _ITERATIONS)
    if hmac.compare_digest(digest.hex(), account.password_hash):
        return account.user
    return None


def get_user(user_id: str) -> User | None:
    account = _ACCOUNTS.get(user_id)
    return account.user if account else None


def list_users() -> list[dict[str, str]]:
    """给登录页下拉框用的身份清单（只有岗位与密级，没有任何凭证）。"""
    return [
        {
            "user_id": account.user.user_id,
            "name": account.user.name,
            "department": account.user.department,
            "title": account.user.title,
            "clearance": account.user.clearance,
            "clearance_label": clearance_label(account.user.clearance),
        }
        for account in _ACCOUNTS.values()
    ]


# ==================== 令牌 ====================
def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _b64decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(body: str) -> str:
    return _b64encode(hmac.new(_secret(), body.encode(), hashlib.sha256).digest())


def issue_token(user: User, ttl_seconds: int | None = None) -> str:
    """签发自校验令牌：``payload.signature``（两段 base64url，无状态）。"""
    payload = {
        "sub": user.user_id,
        "exp": int(time.time()) + (ttl_seconds or _token_ttl_seconds()),
        "jti": uuid.uuid4().hex[:12],
    }
    body = _b64encode(json.dumps(payload, separators=(",", ":")).encode())
    return f"{body}.{_sign(body)}"


def decode_token(token: str) -> User | None:
    """校验签名与过期时间；任何异常都返回 None（调用方统一按 401 处理）。"""
    try:
        body, signature = token.split(".", 1)
    except ValueError:
        return None
    if not hmac.compare_digest(signature, _sign(body)):
        return None
    try:
        payload = json.loads(_b64decode(body))
    except (ValueError, json.JSONDecodeError):
        return None
    if int(payload.get("exp", 0)) < time.time():
        return None
    return get_user(str(payload.get("sub", "")))


# ==================== FastAPI 依赖 ====================
def get_current_user(authorization: str | None = Header(default=None)) -> User:
    """从 ``Authorization: Bearer <token>`` 解析身份；缺失或非法一律 401。"""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="请先登录：缺少 Bearer 令牌",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = decode_token(authorization.split(" ", 1)[1].strip())
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="令牌无效或已过期，请重新登录",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_roles(*allowed: str):
    """角色门：返回一个依赖，身份不满足时 403，并在 detail 里说明缺什么角色。"""

    def dependency(user: User = Depends(get_current_user)) -> User:
        if not user.has_role(*allowed):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"当前身份（{user.name} · {user.title}）没有该操作权限，需要角色：{'/'.join(allowed)}",
            )
        return user

    return dependency
