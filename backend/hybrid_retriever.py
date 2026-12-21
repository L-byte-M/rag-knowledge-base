"""混合检索：向量召回 + BM25 关键词召回，用 RRF 融合。

为什么需要：纯向量在中文短问句上会"语义漂移"。评测里真实出现过一例——
"免费试用可以试用多少天？" 被 bge-small 理解成"员工试用期"，正确答案在
8 名开外（距离 1.12），而它明明和"免费""版本""试用"这些词完全字面重合。
BM25 恰好补这个短板，两者用 RRF（Reciprocal Rank Fusion）融合，不需要把
两套分数换算到同一量纲。

实现取舍：只做"重排候选池"，即向量取 k×3、BM25 取 k×3，融合后取前 k；
BM25 独有的块拿不到向量距离，统一赋候选池里的最大距离，避免置信度虚高。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from langchain_core.documents import Document

from vector_store import VectorStore

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_LATIN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9\.\%]*")


def tokenize(text: str) -> list[str]:
    """中文按字二元组、英文数字按整词切。

    制度类文档里"年假""报销""试用期"这类词以二字词为主，bigram 不需要分词器
    就能覆盖，也避免引入 jieba 这类额外依赖。
    """
    lowered = text.lower()
    tokens = _LATIN_RE.findall(lowered)
    for segment in _CJK_RE.findall(lowered):
        if len(segment) == 1:
            tokens.append(segment)
        else:
            tokens.extend(segment[i : i + 2] for i in range(len(segment) - 1))
    return tokens


class BM25Index:
    """极简 BM25（k1=1.5, b=0.75），语料只有几十上百块，纯 Python 足够。"""

    def __init__(self, chunks: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._tokens = [tokenize(c.page_content) for c in chunks]
        self._tf = [Counter(tokens) for tokens in self._tokens]
        self._len = [len(tokens) for tokens in self._tokens]
        self._avg_len = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter[str] = Counter()
        for tokens in self._tokens:
            df.update(set(tokens))
        total = len(chunks)
        self.idf = {term: math.log(1 + (total - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def search(
        self,
        query: str,
        k: int = 12,
        department: str | None = None,
        allowed_sources: set[str] | None = None,
    ) -> list[tuple[int, float]]:
        """返回 [(块下标, BM25 分数)]，已按分数降序。

        ``allowed_sources`` 必须与向量侧用同一份白名单：只过滤向量库而漏掉 BM25，
        等于给越权文档留了一条"关键词命中"的后门。
        """
        terms = set(tokenize(query))
        scored: list[tuple[int, float]] = []
        for idx, tf in enumerate(self._tf):
            if department and self.chunks[idx].metadata.get("department") != department:
                continue
            if allowed_sources is not None and self.chunks[idx].metadata.get("source_file") not in allowed_sources:
                continue
            score = 0.0
            length = self._len[idx] or 1
            for term in terms:
                freq = tf.get(term)
                if not freq:
                    continue
                idf = self.idf.get(term, 0.0)
                denominator = freq + self.k1 * (1 - self.b + self.b * length / (self._avg_len or 1))
                score += idf * freq * (self.k1 + 1) / denominator
            if score > 0:
                scored.append((idx, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


def chunk_key(doc: Document) -> str:
    meta = doc.metadata
    return f"{meta.get('source_file')}::{meta.get('chunk_id')}"


class HybridRetriever:
    """对外只暴露 ``search``，返回的仍是 [(Document, 距离)]，与纯向量接口一致。"""

    def __init__(self, store: VectorStore, chunks: list[Document], mode: str = "hybrid", rrf_k: int = 60, candidate_factor: int = 3) -> None:
        self.store = store
        self.mode = mode
        self.rrf_k = rrf_k
        self.candidate_factor = candidate_factor
        self._set_chunks(chunks)

    def _set_chunks(self, chunks: list[Document]) -> None:
        self.chunks = chunks
        self.bm25 = BM25Index(chunks) if self.mode == "hybrid" else None

    def rebuild(self) -> None:
        """上传/删除文档后重建 BM25 索引（向量库侧由 VectorStore 负责）。"""
        self._set_chunks(self.store.all_documents())

    def search(
        self,
        query: str,
        k: int = 4,
        department: str | None = None,
        allowed_sources: set[str] | None = None,
    ) -> list[tuple[Document, float]]:
        vector_hits = self.store.search(query, k=k * self.candidate_factor, department=department, allowed_sources=allowed_sources)
        if self.mode != "hybrid" or not self.bm25:
            return vector_hits[:k]

        bm_hits = self.bm25.search(query, k=k * self.candidate_factor, department=department, allowed_sources=allowed_sources)
        if not bm_hits:
            return vector_hits[:k]

        max_distance = max((dist for _, dist in vector_hits), default=2.0)
        distances: dict[str, float] = {chunk_key(doc): dist for doc, dist in vector_hits}
        docs: dict[str, Document] = {chunk_key(doc): doc for doc, _ in vector_hits}

        fused: dict[str, float] = {}
        for rank, (doc, _) in enumerate(vector_hits, start=1):
            key = chunk_key(doc)
            fused[key] = fused.get(key, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, (idx, _) in enumerate(bm_hits, start=1):
            doc = self.chunks[idx]
            key = chunk_key(doc)
            docs.setdefault(key, doc)
            # BM25 独有的块没有向量距离，用候选池最大距离占位（置信度不会虚高）
            distances.setdefault(key, max_distance)
            fused[key] = fused.get(key, 0.0) + 1.0 / (self.rrf_k + rank)

        ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:k]
        return [(docs[key], distances[key]) for key, _ in ordered]

    def debug(self, query: str, k: int = 4) -> dict[str, Any]:
        """对比纯向量与混合检索的排序，评测脚本用它输出对照。"""
        vector_hits = self.store.search(query, k=k * self.candidate_factor)
        hybrid_hits = self.search(query, k=k)
        return {
            "vector": [(d.metadata.get("source_file"), round(s, 3)) for d, s in vector_hits[:k]],
            "hybrid": [(d.metadata.get("source_file"), round(s, 3)) for d, s in hybrid_hits],
        }
