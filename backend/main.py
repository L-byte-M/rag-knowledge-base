"""FastAPI 入口：知识库索引、多会话问答、健康检查、静态前端。

接口一览：
    POST /api/session                  新建会话，返回 session_id
    POST /api/session/{id}/reset       清空该会话的短期记忆
    POST /api/ask                      提问（携带 session_id 即启用多轮）
    POST /api/upload                   上传文档并增量索引
    POST /api/reindex                  重建索引（清空后按 data/docs 重新切分）
    GET  /api/documents                已索引文件清单
    GET  /api/health                   配置、索引、会话状态
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import BASE_DIR, Settings
from document_processor import SUPPORTED_SUFFIXES, load_all_documents, split_file
from embeddings import BGEEmbeddings
from memory import SessionMemory
from rag_assistant import RAGAssistant
from vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rag")

FRONTEND_DIR = BASE_DIR.parent / "frontend"

# 路由先挂在 router 上，等 lifespan / app 定义完再 include（避免"先注册后建 app"）
router = APIRouter()


# ==================== 请求/响应模型 ====================
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="用户问题")
    session_id: Optional[str] = Field(None, description="会话 ID，携带则启用短期记忆与追问改写")
    department: Optional[str] = Field(None, description="按部门隔离检索，留空检索全部")
    use_memory: bool = Field(True, description="是否使用会话记忆（消融对比用）")


class RetrievedItem(BaseModel):
    source: str
    section: str
    department: str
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
    retrieved: list[RetrievedItem]
    latency_ms: float
    timings: dict[str, float]


class SessionResponse(BaseModel):
    session_id: str


def _refresh_retriever() -> None:
    """上传 / 重建索引后同步混合检索里的 BM25 索引（向量库由 VectorStore 自更新）。"""
    assistant = getattr(app.state, "assistant", None)
    if assistant is not None:
        assistant.retriever.rebuild()


@router.get("/api/health")
async def health() -> dict[str, Any]:
    state = app.state
    store: VectorStore = state.store
    return {
        "version": "1.0.0",
        "embedding_model": state.settings.embedding_model,
        "llm_model": state.settings.llm_model,
        "llm_configured": bool(state.settings.llm_api_key),
        "chunk_size": state.settings.chunk_size,
        "top_k": state.settings.top_k,
        "indexed_chunks": store.count,
        "documents": store.list_sources(),
        "memory": state.memory.stats(),
    }


@router.post("/api/session", response_model=SessionResponse)
async def create_session() -> SessionResponse:
    return SessionResponse(session_id=uuid.uuid4().hex)


@router.post("/api/session/{session_id}/reset")
async def reset_session(session_id: str) -> dict[str, Any]:
    cleared = app.state.memory.reset(session_id)
    return {"session_id": session_id, "cleared": cleared}


@router.post("/api/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """同步端点：OpenAI SDK 是阻塞调用，放在线程池里跑，避免堵住事件循环。"""
    assistant: RAGAssistant | None = app.state.assistant
    if assistant is None:
        raise HTTPException(status_code=503, detail="未配置 LLM_API_KEY，问答功能不可用；可先用 eval.py --retrieval 验证检索")
    if app.state.store.count == 0:
        raise HTTPException(status_code=503, detail="知识库为空，请先上传文档或调用 /api/reindex")
    result = assistant.ask(
        question=request.question,
        session_id=request.session_id,
        department=request.department,
        use_memory=request.use_memory,
    )
    return AskResponse(**result)


@router.post("/api/upload")
async def upload(file: UploadFile = File(...), department: Optional[str] = None) -> dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型 {suffix}，支持 {sorted(SUPPORTED_SUFFIXES)}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        chunks_pdf = split_file(
            tmp_path,
            chunk_size=app.state.settings.chunk_size,
            chunk_overlap=app.state.settings.chunk_overlap,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    # 临时文件的 stem 是随机串，这里统一改写为原始文件名与部门
    for chunk in chunks_pdf:
        chunk.metadata["source_file"] = file.filename
        chunk.metadata["department"] = department or chunk.metadata.get("department", "通用")

    store: VectorStore = app.state.store
    store.delete_source(file.filename or "")
    added = store.add_documents(chunks_pdf)
    _refresh_retriever()
    return {"filename": file.filename, "chunks": added, "indexed_chunks": store.count}


@router.post("/api/reindex")
async def reindex() -> dict[str, Any]:
    settings: Settings = app.state.settings
    store: VectorStore = app.state.store
    chunks = load_all_documents(settings.docs_dir, settings.chunk_size, settings.chunk_overlap)
    store.clear()
    store.add_documents(chunks)
    _refresh_retriever()
    return {"documents": len({c.metadata["source_file"] for c in chunks}), "chunks": len(chunks)}


@router.get("/api/documents")
async def documents() -> dict[str, Any]:
    return {"documents": app.state.store.list_sources()}


# ==================== 生命周期 ====================
@asynccontextmanager
async def lifespan(application: FastAPI):
    settings = Settings.from_env()
    application.state.settings = settings
    application.state.memory = SessionMemory(
        max_turns=settings.memory_max_turns,
        ttl_minutes=settings.memory_ttl_minutes,
    )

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

    application.state.assistant = None
    if settings.llm_api_key:
        application.state.assistant = RAGAssistant(store, application.state.memory, settings)
        logger.info("问答助手就绪，模型：%s", settings.llm_model)
    else:
        logger.warning("未配置 LLM_API_KEY：/api/ask 将返回 503，检索功能仍可用")

    yield
    logger.info("服务退出")


app = FastAPI(title="星澜科技知识库问答（RAG 演示）", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
