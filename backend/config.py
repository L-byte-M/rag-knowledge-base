"""集中配置：全部来自环境变量，附安全默认值。

任何一项都能用环境变量覆盖；密钥只从环境变量或本地 .env 读取，仓库只提交 .env.example。
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# 首次运行自动按模板生成 .env：省掉"忘了复制模板导致全是默认值"这一步
_ENV_FILE = BASE_DIR / ".env"
if not _ENV_FILE.exists() and (BASE_DIR / ".env.example").exists():
    shutil.copyfile(BASE_DIR / ".env.example", _ENV_FILE)

# 只加载本目录的 .env，避免误读上层目录的配置
load_dotenv(_ENV_FILE)

# HuggingFace 网络兜底：本地已有模型缓存时默认离线，避免启动时探测子目录白等约 30 秒。
# 首次运行没有缓存会正常下载；需要强制走镜像就在 .env 里配 HF_ENDPOINT 与 HF_HUB_OFFLINE=0。
_HF_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "hub"
_HF_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
if (_HF_CACHE_DIR / ("models--" + _HF_MODEL_NAME.replace("/", "--"))).exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _env_str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value.strip() if value else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """运行期配置快照。"""

    # ---- 大模型（任意 OpenAI 兼容接口）----
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.0
    llm_timeout: float = 60.0

    # ---- 向量化 ----
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_device: str = "cpu"
    # BGE 官方建议：短查询检索长文档时给查询加指令前缀，文档侧不加
    query_instruction: str = "为这个句子生成表示以用于检索相关文章："

    # ---- 切分与检索 ----
    chunk_size: int = 700
    chunk_overlap: int = 100
    # 召回块数：6 是满足最差用例的最小值（#52 的定价块排在第 6 位），再加答案不再变化
    top_k: int = 6
    # 距离阈值兜底：默认 2.0 相当于关闭。评测证明这套语料上它没有区分力——
    # 不可答问题的最近距离（0.883）比可答问题（1.26）还小，设成 1.2 会误拒正常问题。
    # 需要"完全不调模型"的严格模式时再手动调低，并接受误拒。
    max_distance: float = 2.0
    # 检索模式：hybrid（向量 + BM25，RRF 融合）或 vector（纯向量，消融对比用）
    retrieval_mode: str = "hybrid"
    rrf_k: int = 60
    # 候选池倍率：向量与 BM25 各取 k×factor 再融合，实测 3 会漏掉部分表格块，5 更稳
    candidate_factor: int = 5
    # 越权判定余量：无权块比可见块明显更相关时，才判为权限拦截。
    # 0.15 来自实测：真越权的距离差在 0.19~0.58，正常提问在 0.02 以内甚至为负。
    permission_margin: float = 0.15

    # ---- 会话记忆 ----
    memory_max_turns: int = 6
    memory_ttl_minutes: int = 60
    # 拼进 prompt 的历史字符预算（粗估 token，中文约 1 字 ≈ 0.7 token）
    history_char_budget: int = 1200

    # ---- 路径 ----
    docs_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "docs")
    persist_dir: Path = field(default_factory=lambda: BASE_DIR / "chroma_db")
    # 审计表：只存访问元数据（谁/问了什么/命中哪些文档/为何被拒），不存正文
    audit_log_path: Path = field(default_factory=lambda: BASE_DIR / "data" / "audit" / "audit.jsonl")

    @classmethod
    def from_env(cls) -> "Settings":
        """从环境变量构造配置。"""
        settings = cls(
            llm_api_key=_env_str("LLM_API_KEY"),
            llm_base_url=_env_str("LLM_BASE_URL", "https://api.deepseek.com"),
            llm_model=_env_str("LLM_MODEL", "deepseek-chat"),
            llm_temperature=_env_float("LLM_TEMPERATURE", 0.0),
            llm_timeout=_env_float("LLM_TIMEOUT", 60.0),
            embedding_model=_env_str("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"),
            embedding_device=_env_str("EMBEDDING_DEVICE", "cpu"),
            chunk_size=_env_int("CHUNK_SIZE", 700),
            chunk_overlap=_env_int("CHUNK_OVERLAP", 100),
            top_k=_env_int("TOP_K", 6),
            max_distance=_env_float("MAX_DISTANCE", 2.0),
            retrieval_mode=_env_str("RETRIEVAL_MODE", "hybrid"),
            rrf_k=_env_int("RRF_K", 60),
            candidate_factor=_env_int("CANDIDATE_FACTOR", 5),
            permission_margin=_env_float("PERMISSION_MARGIN", 0.15),
            memory_max_turns=_env_int("MEMORY_MAX_TURNS", 6),
            memory_ttl_minutes=_env_int("MEMORY_TTL_MINUTES", 60),
            history_char_budget=_env_int("HISTORY_CHAR_BUDGET", 1200),
        )
        overrides: dict[str, object] = {}
        persist = _env_str("CHROMA_DIR")
        if persist:
            overrides["persist_dir"] = Path(persist)
        audit_path = _env_str("AUDIT_LOG_PATH")
        if audit_path:
            overrides["audit_log_path"] = Path(audit_path)
        return cls(**{**settings.__dict__, **overrides}) if overrides else settings
    def require_llm(self) -> None:
        """需要调用大模型的入口统一校验，缺失时给出可操作的报错。"""
        if not self.llm_api_key:
            raise RuntimeError(
                "未配置 LLM_API_KEY：请在 backend/.env 中填入（参考 .env.example），"
                "或只运行不依赖模型的部分：python eval.py --retrieval"
            )
