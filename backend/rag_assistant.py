"""RAG 主链路：身份鉴权 → 会话记忆 → 追问改写 → 权限过滤检索 → 拼上下文 → 生成 → 回写记忆。

与"每次独立问答"的实现相比，多出来的只有三处，但正是多轮体验的关键：
1. 进入检索的 query 不是用户原话，而是**改写后的独立问题**；
2. 生成时带上最近 N 轮历史（按字符预算裁剪），模型才知道"它"指什么；
3. 回答完成后把本轮写回会话，并记录是否发生了改写（便于观测）。

权限在这里的位置很关键：**改写之后、检索之前**。改写只处理指代，不引入文档内容，
所以它可以放在权限判定之前；而检索必须带着可见文档白名单下推，越权块不会进候选池。
会话记忆按 ``用户::会话`` 隔离，避免 A 切到 B 之后从记忆里把 A 看过的机密答案带出来。
"""

from __future__ import annotations

import time
from typing import Any

from openai import OpenAI

import rbac
from config import Settings
from hybrid_retriever import HybridRetriever
from memory import SessionMemory
from prompt_template import ANSWER_SYSTEM, ANSWER_TEMPLATE, NO_PERMISSION_TEXT, REFUSAL_TEXT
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
        # 文档级策略表与 BM25 索引同源，都来自库里全部块的元数据
        self.acl = rbac.ACLRegistry.from_chunks(self.retriever.chunks)

    def reload_knowledge(self) -> None:
        """上传 / 删除 / 重建索引后调用：BM25 与权限策略表都要跟着刷新。"""
        self.retriever.rebuild()
        self.acl = rbac.ACLRegistry.from_chunks(self.retriever.chunks)

    # ---------------- 主入口 ----------------
    def ask(
        self,
        question: str,
        user: rbac.User,
        session_id: str | None = None,
        department: str | None = None,
        use_memory: bool = True,
        force_rewrite: bool | None = None,
    ) -> dict[str, Any]:
        """返回结构化结果，包含答案、来源、置信度、权限拦截统计与可观测字段。

        ``user`` 是必填参数：漏传会直接抛 TypeError，而不是静悄悄退化成"全库可见"。
        """
        started = time.perf_counter()
        # 记忆按 用户::会话 隔离：换身份复用同一个 session_id，也读不到上一个身份的对话
        memory_key = f"{user.user_id}::{session_id}" if session_id else None
        history = self.memory.history(memory_key) if (memory_key and use_memory) else []

        # 1) 追问改写（只处理指代，不引入文档内容，因此可以放在权限判定之前）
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

        # 2) 权限预过滤 + 检索：白名单同时下推给向量库与 BM25，越权块不参与打分
        allowed = self.acl.allowed_sources(user)
        retrieve_start = time.perf_counter()
        hits = self.retriever.search(
            standalone,
            k=self.settings.top_k,
            department=department,
            allowed_sources=allowed,
        )
        retrieve_ms = (time.perf_counter() - retrieve_start) * 1000

        retrieved = [
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source_file", "unknown"),
                "section": doc.metadata.get("section", ""),
                "department": doc.metadata.get("department", "通用"),
                "classification": doc.metadata.get("classification", "internal"),
                "distance": round(float(score), 4),
                # BGE 向量已归一化，L2 距离 d 与余弦相似度满足 cos = 1 - d²/2
                "similarity": round(max(0.0, 1 - float(score) ** 2 / 2), 4),
            }
            for doc, score in hits
        ]

        # 3) 越权判定：用"全库视角"探一次，比较"无权块"与"可见块"谁更相关。
        #    判定发生在生成之前——越权请求根本不进模型，不依赖模型自不自觉；
        #    探测结果只用于判定与计数，绝不进入上下文。
        best_visible = min((item["distance"] for item in retrieved), default=float("inf"))
        blocked = 0
        best_blocked = float("inf")
        if allowed is not None:
            probe = self.retriever.search(
                standalone,
                k=self.settings.top_k,
                department=department,
                allowed_sources=None,
            )
            blocked_distances = [
                float(score) for doc, score in probe if doc.metadata.get("source_file") not in allowed
            ]
            blocked = len(blocked_distances)
            best_blocked = min(blocked_distances, default=float("inf"))

        permission_blocked = blocked > 0 and best_blocked + self.settings.permission_margin < best_visible

        # 4) 权限拦截 / 无资料 / 全部离题：三种都不调用模型，话术分开
        if permission_blocked or best_visible > self.settings.max_distance:
            if permission_blocked:
                answer = (
                    f"{NO_PERMISSION_TEXT}：当前身份（{user.name} · {user.title} · "
                    f"密级{rbac.clearance_label(user.clearance)}）无权查看与「{question}」相关的资料；"
                    "如确需访问，请联系文档归口部门或 IT 服务台申请授权。"
                )
                refusal_reason = "no_permission"
            else:
                answer = f"{REFUSAL_TEXT}：知识库中没有与该问题匹配的资料，请补充文档或换个问法。"
                refusal_reason = "no_match"
            result = self._build_result(
                answer=answer,
                retrieved=retrieved,
                confidence=0.0,
                standalone=standalone,
                rewritten=need_rewrite and standalone != question,
                rewrite_reason=rewrite_reason,
                refused=True,
                refusal_reason=refusal_reason,
                blocked_candidates=blocked,
                user=user,
                started=started,
                rewrite_ms=rewrite_ms,
                retrieve_ms=retrieve_ms,
                llm_ms=0.0,
            )
            self._remember(memory_key, use_memory, question, standalone, answer, result["rewritten"])
            return result

        # 5) 生成
        context = self._build_context(retrieved)
        history_text = self._history_text(history) if history else "（无）"
        llm_start = time.perf_counter()
        answer = self._generate(context=context, history=history_text, question=question)
        llm_ms = (time.perf_counter() - llm_start) * 1000

        # 置信度取最相关那一块的余弦相似度：4 块里混着低相关块，取均值会系统性偏低
        confidence = max(item["similarity"] for item in retrieved)
        refused = REFUSAL_TEXT in answer
        result = self._build_result(
            answer=answer,
            retrieved=retrieved,
            confidence=round(confidence, 4),
            standalone=standalone,
            rewritten=need_rewrite and standalone != question,
            rewrite_reason=rewrite_reason,
            refused=refused,
            refusal_reason="no_match" if refused else "",
            blocked_candidates=blocked,
            user=user,
            started=started,
            rewrite_ms=rewrite_ms,
            retrieve_ms=retrieve_ms,
            llm_ms=llm_ms,
        )
        self._remember(memory_key, use_memory, question, standalone, answer, result["rewritten"])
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
        memory_key: str | None,
        use_memory: bool,
        question: str,
        standalone: str,
        answer: str,
        rewritten: bool,
    ) -> None:
        if memory_key and use_memory:
            self.memory.append(memory_key, question, standalone, answer, rewritten)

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
        refusal_reason: str,
        blocked_candidates: int,
        user: rbac.User,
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
            "refusal_reason": refusal_reason,
            "blocked_candidates": blocked_candidates,
            "user": user.describe(),
            "retrieved": retrieved,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "timings": {
                "rewrite_ms": round(rewrite_ms, 1),
                "retrieve_ms": round(retrieve_ms, 1),
                "llm_ms": round(llm_ms, 1),
            },
        }
