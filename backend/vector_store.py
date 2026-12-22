"""向量库封装：Chroma 持久化、增量写入、按文件删除、source / 部门过滤。

做成类是因为评测脚本要临时建库、跑完即弃，服务端要固定目录、增量追加，两者只有
这一层不同，上层检索逻辑不用改。
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

COLLECTION_NAME = "knowledge_base"


class VectorStore:
    """薄封装，保留 LangChain Document 语义，距离分数统一返回。"""

    def __init__(self, persist_dir: Path, embedding: Embeddings, collection_name: str = COLLECTION_NAME):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding = embedding
        self.collection_name = collection_name
        self._db = Chroma(
            collection_name=collection_name,
            embedding_function=embedding,
            persist_directory=str(self.persist_dir),
        )

    # ---------------- 写入 ----------------
    def add_documents(self, chunks: Sequence[Document]) -> int:
        if not chunks:
            return 0
        ids = [f"{c.metadata['source_file']}::{c.metadata['chunk_id']}" for c in chunks]
        self._db.add_documents(list(chunks), ids=ids)
        return len(chunks)

    def delete_source(self, source_file: str) -> None:
        """重新上传同一文件时先删旧块，避免知识库出现两套版本。"""
        self._db.delete(where={"source_file": source_file})

    def clear(self) -> None:
        self._db.delete_collection()
        self._db = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding,
            persist_directory=str(self.persist_dir),
        )

    # ---------------- 检索 ----------------
    def search(
        self,
        query: str,
        k: int = 4,
        department: str | None = None,
        allowed_sources: set[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """返回 [(文档, 距离), ...]，距离越小越相关（BGE 向量已归一化，L2 距离 ∈ [0, 2]）。

        ``allowed_sources`` 是权限层算出的可见文档白名单，直接下推成 Chroma 的
        ``source_file $in`` 过滤条件——越权文档在 HNSW 检索阶段就不参与打分，
        不是"检出来再扔掉"，避免越权内容进入候选池后被模型复述。
        ``None`` 表示不过滤（仅系统身份），空集合表示一份都不可见。
        """
        conditions: list[dict[str, object]] = []
        if department:
            conditions.append({"department": department})
        if allowed_sources is not None:
            if not allowed_sources:
                return []
            conditions.append({"source_file": {"$in": sorted(allowed_sources)}})
        if not conditions:
            where: dict[str, object] | None = None
        elif len(conditions) == 1:
            where = conditions[0]
        else:
            where = {"$and": conditions}
        return self._db.similarity_search_with_score(query, k=k, filter=where)

    def all_documents(self) -> list[Document]:
        """取出全部知识块，供 BM25 索引与调试使用。"""
        data = self._db.get(include=["documents", "metadatas"])
        texts = data.get("documents") or []
        metas = data.get("metadatas") or []
        return [Document(page_content=text, metadata=meta or {}) for text, meta in zip(texts, metas)]

    def document_chunks(self, source_file: str) -> list[Document]:
        """取单份文档的全部块，按 chunk_id 升序，供前端预览原文。"""
        data = self._db.get(where={"source_file": source_file}, include=["documents", "metadatas"])
        items = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(data.get("documents") or [], data.get("metadatas") or [])
        ]
        return sorted(items, key=lambda doc: int(doc.metadata.get("chunk_id", 0)))

    def list_sources(self) -> list[dict[str, object]]:
        """列出已索引文件及其块数、密级与可读范围，供前端展示知识库状态。"""
        data = self._db.get(include=["metadatas"])
        counter: dict[str, dict[str, object]] = {}
        for meta in data.get("metadatas") or []:
            name = str(meta.get("source_file", "unknown"))
            entry = counter.setdefault(
                name,
                {
                    "source_file": name,
                    "department": meta.get("department", "通用"),
                    "classification": meta.get("classification", "internal"),
                    "chunks": 0,
                },
            )
            entry["chunks"] = int(entry["chunks"]) + 1
        return sorted(counter.values(), key=lambda x: str(x["source_file"]))

    @property
    def count(self) -> int:
        return int(self._db._collection.count())
