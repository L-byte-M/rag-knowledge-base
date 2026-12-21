"""RAG 主链路：会话记忆 → 追问改写 → 检索 → 拼上下文 → 生成 → 回写记忆。

与"每次独立问答"的实现相比，多出来的只有三处，但正是多轮体验的关键：
1. 进入检索的 query 不是用户原话，而是**改写后的独立问题**；
2. 生成时带上最近 N 轮历史（按字符预算裁剪），模型才知道"它"指什么；
3. 回答完成后把本轮写回会话，并记录是否发生了改写（便于观测）。
"""

from __future__ import annotations

import time
from typing import Any

from openai import OpenAI

from config import Settings
from hybrid_retriever import HybridRetriever
from memory import SessionMemory
from prompt_template import ANSWER_SYSTEM, ANSWER_TEMPLATE, REFUSAL_TEXT
from query_rewriter import QueryRewriter
from vector_store import VectorStore


class RAGAssistant:
    """面向单个知识库的问答助手（多会话共享同一向量库）。"""

    def __init__(
        self,
        store: VectorStore,
        memory: SessionMemory,
        settings: Settings,
        client: OpenAI | None = None,
    ) -> None:
        settings.require_llm()
        self.settings = settings
        self.store = store
        self.memory = memory
        self.client = client or OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout,
        )
        self.rewriter = QueryRewriter(
            self.client,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout,
        )
        self.retriever = HybridRetriever(
            store,
            store.all_documents(),
            mode=settings.retrieval_mode,
            rrf_k=settings.rrf_k,
            candidate_factor=settings.candidate_factor,
        )

    # ---------------- 主入口 ----------------
    def ask(
        self,
        question: str,
        session_id: str | None = None,
        department: str | None = None,
        use_memory: bool = True,
        force_rewrite: bool | None = None,
    ) -> dict[str, Any]:
        """返回结构化结果，包含答案、来源、置信度与可观测字段。"""
        started = time.perf_counter()
        history = self.memory.history(session_id) if (session_id and use_memory) else []

        # 1) 追问改写
        rewrite_start = time.perf_counter()
        if force_rewrite is True:
            need_rewrite, rewrite_reason = bool(history), "强制改写（消融实验）"
        elif force_rewrite is False:
            need_rewrite, rewrite_reason = False, "关闭改写（消融实验）"
        else:
            need_rewrite, rewrite_reason = self.rewriter.should_rewrite(question, history)

        standalone = question
        if need_rewrite:
            standalone, _ = self.rewriter.rewrite(question, history)
        rewrite_ms = (time.perf_counter() - rewrite_start) * 1000

        # 2) 检索（用改写后的 query）
        retrieve_start = time.perf_counter()
        hits = self.retriever.search(standalone, k=self.settings.top_k, department=department)
        retrieve_ms = (time.perf_counter() - retrieve_start) * 1000

        retrieved = [
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source_file", "unknown"),
                "section": doc.metadata.get("section", ""),
                "department": doc.metadata.get("department", "通用"),
                "distance": round(float(score), 4),
                # BGE 向量已归一化，L2 距离 d 与余弦相似度满足 cos = 1 - d²/2
                "similarity": round(max(0.0, 1 - float(score) ** 2 / 2), 4),
            }
            for doc, score in hits
        ]

        # 3) 距离阈值兜底：全部召回块都离题时直接拒答，省一次模型调用
        best_distance = min((item["distance"] for item in retrieved), default=float("inf"))
        if not retrieved or best_distance > self.settings.max_distance:
            answer = f"{REFUSAL_TEXT}：知识库中没有与该问题匹配的资料，请补充文档或换个问法。"
            result = self._build_result(
                answer=answer,
                retrieved=retrieved,
                confidence=0.0,
                standalone=standalone,
                rewritten=need_rewrite and standalone != question,
                rewrite_reason=rewrite_reason,
                refused=True,
                started=started,
                rewrite_ms=rewrite_ms,
                retrieve_ms=retrieve_ms,
                llm_ms=0.0,
            )
            self._remember(session_id, use_memory, question, standalone, answer, result["rewritten"])
            return result

        # 4) 生成
        context = self._build_context(retrieved)
        history_text = self._history_text(history) if history else "（无）"
        llm_start = time.perf_counter()
        answer = self._generate(context=context, history=history_text, question=question)
        llm_ms = (time.perf_counter() - llm_start) * 1000

        # 置信度取最相关那一块的余弦相似度：4 块里混着低相关块，取均值会系统性偏低
        confidence = max(item["similarity"] for item in retrieved)
        result = self._build_result(
            answer=answer,
            retrieved=retrieved,
            confidence=round(confidence, 4),
            standalone=standalone,
            rewritten=need_rewrite and standalone != question,
            rewrite_reason=rewrite_reason,
            refused=REFUSAL_TEXT in answer,
            started=started,
            rewrite_ms=rewrite_ms,
            retrieve_ms=retrieve_ms,
            llm_ms=llm_ms,
        )
        self._remember(session_id, use_memory, question, standalone, answer, result["rewritten"])
        return result

    # ---------------- 内部方法 ----------------
    @staticmethod
    def _build_context(retrieved: list[dict[str, Any]]) -> str:
        blocks = []
        for idx, item in enumerate(retrieved, start=1):
            blocks.append(f"[{idx}] 来源：{item['source']} · {item['section']}\n{item['content']}")
        return "\n\n---\n\n".join(blocks)

    def _history_text(self, history: list) -> str:
        """把历史拼成 prompt 文本，从最近一轮往前累加，超出字符预算即截断。"""
        budget = self.settings.history_char_budget
        lines: list[str] = []
        used = 0
        for turn in reversed(history):
            line = f"用户：{turn.question}\n助手：{turn.answer[:200]}"
            if used + len(line) > budget and lines:
                break
            lines.append(line)
            used += len(line)
        return "\n\n".join(reversed(lines))

    def _generate(self, context: str, history: str, question: str) -> str:
        prompt = ANSWER_TEMPLATE.format(context=context, history=history, question=question)
        response = self.client.chat.completions.create(
            model=self.settings.llm_model,
            messages=[
                {"role": "system", "content": ANSWER_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=self.settings.llm_temperature,
            max_tokens=600,
            timeout=self.settings.llm_timeout,
        )
        return (response.choices[0].message.content or "").strip()

    def _remember(
        self,
        session_id: str | None,
        use_memory: bool,
        question: str,
        standalone: str,
        answer: str,
        rewritten: bool,
    ) -> None:
        if session_id and use_memory:
            self.memory.append(session_id, question, standalone, answer, rewritten)

    @staticmethod
    def _build_result(
        *,
        answer: str,
        retrieved: list[dict[str, Any]],
        confidence: float,
        standalone: str,
        rewritten: bool,
        rewrite_reason: str,
        refused: bool,
        started: float,
        rewrite_ms: float,
        retrieve_ms: float,
        llm_ms: float,
    ) -> dict[str, Any]:
        sources: list[str] = []
        citations: list[str] = []
        for item in retrieved:
            if item["source"] not in sources:
                sources.append(item["source"])
            cite = f"{item['source']} · {item['section']}"
            if cite not in citations:
                citations.append(cite)
        return {
            "answer": answer,
            "sources": sources,
            "citations": citations,
            "confidence": confidence,
            "standalone_question": standalone,
            "rewritten": rewritten,
            "rewrite_reason": rewrite_reason,
            "refused": refused,
            "retrieved": retrieved,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "timings": {
                "rewrite_ms": round(rewrite_ms, 1),
                "retrieve_ms": round(retrieve_ms, 1),
                "llm_ms": round(llm_ms, 1),
            },
        }
