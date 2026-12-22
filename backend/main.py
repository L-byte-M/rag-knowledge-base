"""FastAPI 入口：登录鉴权、知识库索引、多会话问答、审计、健康检查、静态前端。

除 /api/health、/api/auth/login、/api/auth/users 外，端点都需要 Bearer 令牌，括号里标的是
角色要求：

    POST /api/auth/login               登录，换取 Bearer 令牌
    GET  /api/auth/users               演示身份清单（登录页下拉框）
    GET  /api/me                       当前身份、可见文档数、可执行操作
    POST /api/session                  新建会话，返回 session_id
    POST /api/session/{id}/reset       清空该会话的短期记忆（按用户隔离）
    POST /api/ask                      提问（携带 session_id 即启用多轮）
    POST /api/upload                   上传文档并增量索引（editor / it_admin）
    POST /api/reindex                  重建索引（it_admin）
    GET  /api/documents                仅返回当前身份有权访问的文档
    GET  /api/audit                    最近审计记录与总览（it_admin）
    GET  /api/health                   配置、索引、会话状态（不含文档名）
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import auth
import rbac
from audit import AuditLog
from config import BASE_DIR, Settings
from document_processor import SUPPORTED_SUFFIXES, load_all_documents, split_file
from embeddings import BGEEmbeddings
from memory import SessionMemory
from rag_assistant import RAGAssistant
from vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rag")

FRONTEND_DIR = BASE_DIR.parent / "frontend"

# 切块时写在正文前的【文档名｜章节】前缀，预览时去掉（格式见 document_processor）
_CHUNK_PREFIX_RE = re.compile(r"^【[^】]*】\s*")

# 路由先挂在 router 上，等 lifespan / app 定义完再 include（避免"先注册后建 app"）
router = APIRouter()


# ==================== 请求/响应模型 ====================
class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="用户问题")
    session_id: Optional[str] = Field(None, description="会话 ID，携带则启用短期记忆与追问改写")
    department: Optional[str] = Field(None, description="按部门隔离检索，留空检索全部")
    use_memory: bool = Field(True, description="是否使用会话记忆（消融对比用）")


class RetrievedItem(BaseModel):
    source: str
    section: str
    department: str
    classification: str
    distance: float
    similarity: float


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    citations: list[str]
    confidence: float
    standalone_question: str
    rewritten: bool
    rewrite_reason: str
    refused: bool
    refusal_reason: str
    blocked_candidates: int
    user: dict[str, Any]
    retrieved: list[RetrievedItem]
    latency_ms: float
    timings: dict[str, float]


class SessionResponse(BaseModel):
    session_id: str


# ==================== 内部工具 ====================
def _acl() -> rbac.ACLRegistry:
    """取文档级策略表；未配置模型时助手不存在，退化为按库里块现算一份。"""
    assistant: RAGAssistant | None = getattr(app.state, "assistant", None)
    if assistant is not None:
        return assistant.acl
    return rbac.ACLRegistry.from_chunks(app.state.store.all_documents())


def _refresh_retriever() -> None:
    """上传 / 重建索引后同步 BM25、权限策略表与 health 里的统计（向量库由 VectorStore 自更新）。"""
    assistant = getattr(app.state, "assistant", None)
    if assistant is not None:
        assistant.reload_knowledge()
    if hasattr(app.state, "acl_stats"):
        app.state.acl_stats = rbac.ACLRegistry.from_chunks(app.state.store.all_documents()).stats()


def _audit() -> AuditLog:
    return app.state.audit


# ==================== 鉴权 ====================
@router.post("/api/auth/login")
async def login(request: LoginRequest) -> dict[str, Any]:
    user = auth.verify_password(request.username, request.password)
    if user is None:
        # 账号不存在与口令错误返回同一句话，避免账号枚举
        raise HTTPException(status_code=401, detail="账号或口令错误")
    token = auth.issue_token(user)
    logger.info("登录成功：%s（%s）", user.name, user.title)
    return {"token": token, "user": user.describe()}


@router.get("/api/auth/users")
async def demo_users() -> dict[str, Any]:
    """演示环境的身份清单；真实环境由企业 SSO 提供，不应暴露账号列表。"""
    return {"users": auth.list_users()}


@router.get("/api/me")
async def me(user: rbac.User = Depends(auth.get_current_user)) -> dict[str, Any]:
    visible = _acl().visible_documents(user)
    return {
        "user": user.describe(),
        "visible_documents": len(visible),
        "stores": _acl().stats(),
        "can": {
            "ask": True,
            "upload": user.has_role("editor", "it_admin"),
            "reindex": user.has_role("it_admin"),
            "audit": user.has_role("it_admin"),
        },
    }


# ==================== 知识库状态 ====================
@router.get("/api/health")
async def health() -> dict[str, Any]:
    """公开健康检查：只给统计量，不给文档名（文档清单是有权限的接口）。"""
    state = app.state
    store: VectorStore = state.store
    return {
        "version": "1.1.0",
        "embedding_model": state.settings.embedding_model,
        "llm_model": state.settings.llm_model,
        "llm_configured": bool(state.settings.llm_api_key),
        "chunk_size": state.settings.chunk_size,
        "top_k": state.settings.top_k,
        "indexed_chunks": store.count,
        "documents": len(store.list_sources()),
        "acl": state.acl_stats if hasattr(state, "acl_stats") else None,
        "memory": state.memory.stats(),
    }


@router.get("/api/documents")
async def documents(user: rbac.User = Depends(auth.get_current_user)) -> dict[str, Any]:
    """只返回当前身份可读的文档；被拦下的只给数量，不给名字（不泄露文档存在性）。"""
    acl = _acl()
    counts: dict[str, int] = {
        str(item["source_file"]): int(item["chunks"]) for item in app.state.store.list_sources()
    }
    visible = acl.visible_documents(user)
    for doc in visible:
        doc["chunks"] = counts.get(str(doc["source_file"]), 0)
    return {"documents": visible, "hidden": len(acl.denied_documents(user))}


@router.get("/api/documents/{filename}")
async def document_detail(filename: str, user: rbac.User = Depends(auth.get_current_user)) -> dict[str, Any]:
    """返回单份文档的正文：按知识块顺序拼接，去掉块首的【文档｜章节】前缀。

    无权访问与文件不存在都返回 404，避免用状态码确认某份文档是否存在。
    查看动作写审计（action=view_document），只记文档名与块数。
    """
    acl = _acl()
    policy = acl.policy_for(filename)
    if policy is None or rbac.check_read(user, policy) is not None:
        raise HTTPException(status_code=404, detail="文档不存在或无权访问")

    chunks = app.state.store.document_chunks(filename)
    sections: list[dict[str, str]] = []
    for chunk in chunks:
        section = str(chunk.metadata.get("section") or "")
        text = _CHUNK_PREFIX_RE.sub("", chunk.page_content).strip()
        if sections and sections[-1]["section"] == section:
            sections[-1]["content"] += "\n\n" + text
        else:
            sections.append({"section": section, "content": text})

    _audit().record(
        action="view_document",
        user=user.describe(),
        extra={"document": filename, "chunks": len(chunks), "sections": len(sections)},
    )
    return {
        **policy.describe(),
        "chunk_count": len(chunks),
        "sections": sections,
    }


# ==================== 会话 ====================
@router.post("/api/session", response_model=SessionResponse)
async def create_session(user: rbac.User = Depends(auth.get_current_user)) -> SessionResponse:
    return SessionResponse(session_id=uuid.uuid4().hex)


@router.post("/api/session/{session_id}/reset")
async def reset_session(session_id: str, user: rbac.User = Depends(auth.get_current_user)) -> dict[str, Any]:
    # 记忆键与问答链路保持一致：用户::会话
    cleared = app.state.memory.reset(f"{user.user_id}::{session_id}")
    return {"session_id": session_id, "cleared": cleared}


# ==================== 问答 ====================
@router.post("/api/ask", response_model=AskResponse)
def ask(request: AskRequest, user: rbac.User = Depends(auth.get_current_user)) -> AskResponse:
    """同步端点：OpenAI SDK 是阻塞调用，放在线程池里跑，避免堵住事件循环。"""
    assistant: RAGAssistant | None = app.state.assistant
    if assistant is None:
        raise HTTPException(status_code=503, detail="未配置 LLM_API_KEY，问答功能不可用；可先用 eval.py --retrieval 验证检索")
    if app.state.store.count == 0:
        raise HTTPException(status_code=503, detail="知识库为空，请先上传文档或调用 /api/reindex")

    result = assistant.ask(
        question=request.question,
        user=user,
        session_id=request.session_id,
        department=request.department,
        use_memory=request.use_memory,
    )
    _audit().record(
        action="ask",
        user=user.describe(),
        question=request.question,
        standalone=result["standalone_question"],
        retrieved=result["retrieved"],
        blocked_candidates=result["blocked_candidates"],
        refused=result["refused"],
        refusal_reason=result["refusal_reason"],
        latency_ms=result["latency_ms"],
    )
    return AskResponse(**result)


# ==================== 文档管理 ====================
@router.post("/api/upload")
async def upload(
    file: UploadFile = File(...),
    department: Optional[str] = None,
    user: rbac.User = Depends(auth.require_roles("editor", "it_admin")),
) -> dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型 {suffix}，支持 {sorted(SUPPORTED_SUFFIXES)}")

    # 只取 basename：避免 source_file 带路径，也防止写到 docs 目录之外
    safe_name = Path(file.filename or f"upload{suffix}").name
    if not safe_name:
        raise HTTPException(status_code=400, detail="文件名为空")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        chunks_pdf = split_file(
            tmp_path,
            chunk_size=app.state.settings.chunk_size,
            chunk_overlap=app.state.settings.chunk_overlap,
        )

        # 临时文件的 stem 是随机串，这里统一改写为原始文件名与部门（密级取文件自带的前置元数据）
        for chunk in chunks_pdf:
            chunk.metadata["source_file"] = safe_name
            chunk.metadata["department"] = department or chunk.metadata.get("department", "通用")

        if not chunks_pdf:
            raise HTTPException(status_code=400, detail="文件里没有解析出可用内容")

        # 入口处 fail-closed：高密级文档没写可读范围就拒绝入库，问题在源头暴露
        acl_error = rbac.validate_acl(chunks_pdf[0].metadata)
        if acl_error:
            raise HTTPException(status_code=400, detail=acl_error)

        # 原文落盘：/api/reindex 是从 data/docs 重建索引的，不落盘会让上传的文档在重建后消失
        docs_dir: Path = app.state.settings.docs_dir
        docs_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tmp_path, docs_dir / safe_name)
    finally:
        tmp_path.unlink(missing_ok=True)

    store: VectorStore = app.state.store
    store.delete_source(safe_name)
    added = store.add_documents(chunks_pdf)
    _refresh_retriever()
    _audit().record(
        action="upload",
        user=user.describe(),
        extra={"filename": safe_name, "chunks": added},
    )
    return {"filename": safe_name, "chunks": added, "indexed_chunks": store.count}


@router.post("/api/reindex")
async def reindex(user: rbac.User = Depends(auth.require_roles("it_admin"))) -> dict[str, Any]:
    settings: Settings = app.state.settings
    store: VectorStore = app.state.store
    chunks = load_all_documents(settings.docs_dir, settings.chunk_size, settings.chunk_overlap)
    store.clear()
    store.add_documents(chunks)
    _refresh_retriever()
    _audit().record(
        action="reindex",
        user=user.describe(),
        extra={"documents": len({c.metadata["source_file"] for c in chunks}), "chunks": len(chunks)},
    )
    return {"documents": len({c.metadata["source_file"] for c in chunks}), "chunks": len(chunks)}


# ==================== 审计 ====================
@router.get("/api/audit")
async def audit_records(
    limit: int = 50,
    user_id: Optional[str] = None,
    user: rbac.User = Depends(auth.require_roles("it_admin")),
) -> dict[str, Any]:
    log = _audit()
    return {"stats": log.stats(), "records": log.recent(limit=min(max(limit, 1), 200), user_id=user_id)}


# ==================== 生命周期 ====================
@asynccontextmanager
async def lifespan(application: FastAPI):
    settings = Settings.from_env()
    application.state.settings = settings
    application.state.memory = SessionMemory(
        max_turns=settings.memory_max_turns,
        ttl_minutes=settings.memory_ttl_minutes,
    )
    application.state.audit = AuditLog(settings.audit_log_path)

    logger.info("加载向量化模型：%s（device=%s）", settings.embedding_model, settings.embedding_device)
    embedding = BGEEmbeddings(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        query_instruction=settings.query_instruction,
    )
    application.state.embedding = embedding

    store = VectorStore(settings.persist_dir, embedding)
    application.state.store = store

    if store.count == 0 and settings.docs_dir.exists():
        logger.info("向量库为空，按 %s 建立索引……", settings.docs_dir)
        chunks = load_all_documents(settings.docs_dir, settings.chunk_size, settings.chunk_overlap)
        store.add_documents(chunks)
    logger.info("索引就绪：%d 个知识块", store.count)
    acl = rbac.ACLRegistry.from_chunks(store.all_documents())
    application.state.acl_stats = acl.stats()
    logger.info("权限策略表：%s", application.state.acl_stats)
    unconfigured = acl.unconfigured()
    if unconfigured:
        logger.error("以下高密级文档未声明可读范围，将对所有身份零召回：%s", unconfigured)

    application.state.assistant = None
    if settings.llm_api_key:
        application.state.assistant = RAGAssistant(store, application.state.memory, settings)
        logger.info("问答助手就绪，模型：%s", settings.llm_model)
    else:
        logger.warning("未配置 LLM_API_KEY：/api/ask 将返回 503，检索功能仍可用")

    yield
    logger.info("服务退出")


app = FastAPI(title="星澜科技知识库问答（RAG 演示）", version="1.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    # 唯一启动入口：python main.py（等价于 uvicorn main:app，跨平台无需批处理脚本）
    import socket
    import sys

    try:
        import uvicorn
    except ModuleNotFoundError:
        raise SystemExit(
            "缺少依赖 uvicorn，请先安装：\n"
            f"    {sys.executable} -m pip install -r requirements.txt"
        )

    port = int(os.getenv("PORT", "8000"))
    # 端口预检：否则要先花几十秒加载模型，最后才报"端口被占用"（实测踩过）
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(
                f"端口 {port} 已被占用，可能已有一个服务在运行。\n"
                f"    换个端口：PORT={port + 1} python main.py\n"
                f"    或先关闭占用该端口的进程（Windows: netstat -ano | findstr :{port}）"
            )
    print("=" * 62)
    print(" 星澜科技知识库问答（RAG + 权限演示）")
    print(f" 地址：http://127.0.0.1:{port}/")
    print(" 演示账号：zhaoliu / zl@2026  外包访客，仅 1 篇可见")
    print("           lisi    / ls@2026  HR，可见 9 篇")
    print("           sunqi   / sq@2026  IT 管理员，可见审计日志")
    if not os.getenv("LLM_API_KEY"):
        print(" 未配置 LLM_API_KEY：问答返回 503，登录/权限/检索评测仍可用")
    print(" 按 Ctrl+C 停止")
    print("=" * 62)
    uvicorn.run("main:app", host="127.0.0.1", port=port, log_level="info")
