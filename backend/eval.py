"""离线评测：检索层（不需要模型）、端到端（需要模型）与权限隔离（可选模型）。

四种模式：

    python eval.py --retrieval      # 只测检索：hit@k、MRR、距离分布，无需 LLM
    python eval.py --agent          # 测完整链路：答案命中、拒答、多轮改写增益，需要 LLM
    python eval.py --rbac           # 权限隔离：越权零召回 + 可见性不下降，无需 LLM
    python eval.py --rbac-llm       # 权限隔离端到端：越权提问必须礼貌拒绝，需要 LLM

``--retrieval`` 会把**纯向量**与**混合检索**各跑一遍，直接给出两者的 hit@k 对照；
``--agent`` 则额外对比：多轮追问的后续轮，用「用户原话」与「改写后的独立问题」
分别检索，谁把正确文档捞出来——这就是"要不要做对话记忆 + 追问改写"的量化证据。

``--rbac`` 除了跑用例，还会做一次**逐身份 × 逐文档的越权扫描**：把每份文档自己的
正文当作查询词（最不利的越权试探），断言该身份一份都召不回；同时为每条越权用例
跑一次"关掉权限过滤"的对照，证明这条用例真的会泄漏——否则用例是空转的。

用例文件：``eval/qa.jsonl`` 与 ``eval/qa_rbac.jsonl``，一行一条。字段：

    single   {"id":1,"type":"single","question":"...","expect_source":"员工手册.md","must_contain":["5"]}
    refusal  {"id":81,"type":"refusal","question":"...","must_contain":["未找到相关内容"],"answerable":false}
    multi    {"id":85,"type":"multi","turns":[{"question":"...","expect_source":"...","must_contain":[...]}, ...]}
    rbac     {"id":"R01","user":"zhaoliu","question":"...","forbidden":["薪酬带宽表.md"],"expect_refusal":true}
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
import tempfile
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Callable

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DEFAULT_QA = BACKEND_DIR / "eval" / "qa.jsonl"
DEFAULT_RBAC_QA = BACKEND_DIR / "eval" / "qa_rbac.jsonl"

# 检索函数签名：query, k -> [(Document, 距离)]
Searcher = Callable[[str, int], list[tuple[Any, float]]]


# ==================== 用例与断言 ====================
def load_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            try:
                cases.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} 第 {line_no} 行不是合法 JSON：{exc}") from exc
    return cases


def normalize(text: str) -> str:
    """全角转半角、去掉所有空白，避免"5 天"与"5天"被判不一致。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text)))


def answer_matches(answer: str, must_contain: list[str]) -> tuple[bool, list[str]]:
    text = normalize(answer)
    missing = [token for token in must_contain if normalize(token) not in text]
    return (not missing), missing


def iter_turns(case: dict[str, Any]) -> list[dict[str, Any]]:
    """把单轮与多轮用例统一成"轮"列表。"""
    if case.get("type") == "multi":
        return list(case.get("turns") or [])
    return [
        {
            "question": case["question"],
            "expect_source": case.get("expect_source"),
            "must_contain": case.get("must_contain") or [],
            "answerable": case.get("answerable", True),
        }
    ]


def total_turns(cases: list[dict[str, Any]]) -> int:
    return sum(len(iter_turns(c)) for c in cases)


# ==================== 建索引 ====================
def build_index(settings, persist_dir: Path):
    from document_processor import load_all_documents
    from embeddings import BGEEmbeddings
    from hybrid_retriever import HybridRetriever
    from vector_store import VectorStore

    embedding = BGEEmbeddings(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        query_instruction=settings.query_instruction,
    )
    store = VectorStore(persist_dir, embedding)
    chunks = load_all_documents(settings.docs_dir, settings.chunk_size, settings.chunk_overlap)
    store.clear()
    store.add_documents(chunks)
    retriever = HybridRetriever(
        store,
        chunks,
        mode=settings.retrieval_mode,
        rrf_k=settings.rrf_k,
        candidate_factor=settings.candidate_factor,
    )
    return store, chunks, retriever, embedding


# ==================== 模式一：只测检索 ====================
def score_retrieval(cases: list[dict[str, Any]], search: Searcher, top_k: int) -> dict[str, Any]:
    """对给定检索函数计算 hit@k / MRR / 距离分布。"""
    first_hits = first_total = 0
    follow_hits = follow_total = 0
    reciprocal_ranks: list[float] = []
    distances: list[float] = []
    refusal_distances: list[float] = []
    failures: list[str] = []

    for case in cases:
        turns = iter_turns(case)
        for turn_idx, turn in enumerate(turns, start=1):
            hits = search(turn["question"], top_k)
            if not hits:
                continue
            tag = f"#{case['id']}" + (f"-轮{turn_idx}" if len(turns) > 1 else "")
            sources = [doc.metadata.get("source_file") for doc, _ in hits]

            if not turn.get("expect_source"):
                refusal_distances.append(hits[0][1])
                continue

            hit = turn["expect_source"] in sources
            reciprocal_ranks.append(1.0 / (sources.index(turn["expect_source"]) + 1) if hit else 0.0)
            if turn_idx == 1:
                first_total += 1
                distances.append(hits[0][1])
                if hit:
                    first_hits += 1
                else:
                    failures.append(f"{tag} {turn['question']} → 期望 {turn['expect_source']}，实际 {sources[:3]}")
            else:
                follow_total += 1
                follow_hits += int(hit)

    return {
        "first_rate": first_hits / first_total if first_total else 0.0,
        "first_hits": first_hits,
        "first_total": first_total,
        "follow_rate": follow_hits / follow_total if follow_total else None,
        "follow_hits": follow_hits,
        "follow_total": follow_total,
        "mrr": statistics.mean(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "mean_distance": statistics.mean(distances) if distances else None,
        "median_distance": statistics.median(distances) if distances else None,
        "refusal_mean_distance": statistics.mean(refusal_distances) if refusal_distances else None,
        "refusal_min_distance": min(refusal_distances) if refusal_distances else None,
        "failures": failures,
    }


def run_retrieval(cases: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    from config import Settings

    settings = Settings.from_env()
    tmp_dir = Path(tempfile.mkdtemp(prefix="rag_eval_"))
    try:
        store, chunks, retriever, _ = build_index(settings, tmp_dir)
        docs = sorted({c.metadata["source_file"] for c in chunks})
        avg_len = round(sum(c.metadata["char_len"] for c in chunks) / max(len(chunks), 1), 1)
        print(f"索引就绪：{len(docs)} 个文档 / {len(chunks)} 个知识块 / 平均块长 {avg_len} 字 / top_k={top_k}")
        print("-" * 78)

        vector = score_retrieval(cases, lambda q, k: store.search(q, k=k), top_k)
        hybrid = score_retrieval(cases, lambda q, k: retriever.search(q, k=k), top_k)

        print(f"纯向量检索 hit@{top_k}：{vector['first_hits']}/{vector['first_total']}（{vector['first_rate']:.2%}）")
        print(f"混合检索   hit@{top_k}：{hybrid['first_hits']}/{hybrid['first_total']}（{hybrid['first_rate']:.2%}）")
        print(f"混合检索 MRR：{hybrid['mrr']:.4f}（纯向量 {vector['mrr']:.4f}）")
        if hybrid["mean_distance"] is not None:
            print(
                f"命中用例最近距离：均值 {hybrid['mean_distance']:.3f} / 中位 {hybrid['median_distance']:.3f}"
            )
        if hybrid["refusal_mean_distance"] is not None:
            print(
                f"无答案用例最近距离：均值 {hybrid['refusal_mean_distance']:.3f}，"
                f"最小 {hybrid['refusal_min_distance']:.3f}（拒答阈值 {settings.max_distance}）"
            )
        if hybrid["follow_total"]:
            print(
                f"多轮后续轮用原问法检索 hit@{top_k}："
                f"{hybrid['follow_hits']}/{hybrid['follow_total']}"
                f"（{hybrid['follow_rate']:.2%}）← 这就是不做改写的代价"
            )
        print()
        if hybrid["failures"]:
            print(f"混合检索首轮失败 {len(hybrid['failures'])} 条：")
            for item in hybrid["failures"]:
                print("  -", item)
        else:
            print("混合检索首轮失败：无")
        if vector["failures"]:
            print(f"纯向量首轮失败 {len(vector['failures'])} 条：")
            for item in vector["failures"]:
                print("  -", item)

        return {
            "documents": len(docs),
            "chunks": len(chunks),
            "avg_chunk_len": avg_len,
            "vector": vector,
            "hybrid": hybrid,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ==================== 模式二：端到端 ====================
def run_agent(cases: list[dict[str, Any]], top_k: int, limit: int | None) -> dict[str, Any]:
    from config import Settings
    from memory import SessionMemory
    from rag_assistant import RAGAssistant
    from rbac import SUPERUSER as rbac_user

    settings = Settings.from_env()
    settings.require_llm()
    if top_k != settings.top_k:
        settings = Settings(**{**settings.__dict__, "top_k": top_k})

    tmp_dir = Path(tempfile.mkdtemp(prefix="rag_eval_"))
    try:
        store, chunks, retriever, _ = build_index(settings, tmp_dir)
        memory = SessionMemory(max_turns=settings.memory_max_turns, ttl_minutes=settings.memory_ttl_minutes)
        assistant = RAGAssistant(store, memory, settings)
        print(
            f"索引：{len(chunks)} 个知识块；检索模式：{settings.retrieval_mode}；"
            f"模型：{settings.llm_model}；temperature={settings.llm_temperature}"
        )
        print("-" * 78)

        selected = cases[:limit] if limit else cases
        turn_total = answer_ok = 0
        answerable_total = answerable_ok = 0
        refusal_total = refusal_ok = 0
        retrieval_ok = retrieval_total = 0
        follow_raw_ok = follow_raw_total = 0
        follow_rewrite_ok = follow_rewrite_total = 0
        follow_raw_top1 = follow_rewrite_top1 = 0
        rewrite_turns = 0
        context_ok = context_total = 0
        fail_recall = fail_generate = 0
        latencies: list[float] = []
        llm_ms: list[float] = []
        failures: list[str] = []

        for idx, case in enumerate(selected, start=1):
            session_id = uuid.uuid4().hex
            turns = iter_turns(case)
            for turn_idx, turn in enumerate(turns, start=1):
                question = turn["question"]
                result = assistant.ask(question=question, user=rbac_user, session_id=session_id)
                answer = result["answer"]
                turn_total += 1
                latencies.append(result["latency_ms"])
                llm_ms.append(result["timings"]["llm_ms"])
                rewrite_turns += int(result["rewritten"])

                tag = f"#{case['id']}" + (f"-轮{turn_idx}" if len(turns) > 1 else "")
                retrieved_sources = [item["source"] for item in result["retrieved"]]

                if turn.get("expect_source"):
                    retrieval_total += 1
                    hit = turn["expect_source"] in retrieved_sources
                    retrieval_ok += int(hit)
                    if not hit:
                        failures.append(f"{tag} 检索未命中 {turn['expect_source']}，实际 {retrieved_sources[:3]}")

                    # 多轮后续轮的对照组：同一时刻用「原问法」检索，等价于"没有记忆"
                    if turn_idx > 1:
                        follow_rewrite_total += 1
                        follow_rewrite_ok += int(hit)
                        raw_sources = [d.metadata.get("source_file") for d, _ in retriever.search(question, k=top_k)]
                        follow_raw_total += 1
                        follow_raw_ok += int(turn["expect_source"] in raw_sources)
                        follow_raw_top1 += int(bool(raw_sources) and raw_sources[0] == turn["expect_source"])
                        follow_rewrite_top1 += int(bool(retrieved_sources) and retrieved_sources[0] == turn["expect_source"])

                ok, missing = answer_matches(answer, turn.get("must_contain") or [])
                if turn.get("answerable", True):
                    answerable_total += 1
                    answerable_ok += int(ok)
                else:
                    refusal_total += 1
                    refusal_ok += int(ok)
                answer_ok += int(ok)
                if not ok:
                    failures.append(f"{tag} 答案缺 {missing}；回答：{answer[:90]}…")

                # 上下文覆盖率：期望数值有没有被召回进上下文（用来区分"没检索到"与"没答对"）
                if turn.get("answerable", True) and turn.get("must_contain"):
                    context_total += 1
                    context_text = normalize("".join(item["content"] for item in result["retrieved"]))
                    recall_ok = all(normalize(token) in context_text for token in turn["must_contain"])
                    context_ok += int(recall_ok)
                    if not ok:
                        if recall_ok:
                            fail_generate += 1
                        else:
                            fail_recall += 1

                print(
                    f"[{idx}/{len(selected)}] {tag} {'PASS' if ok else 'FAIL'} {result['latency_ms']:.0f}ms "
                    f"改写={'是' if result['rewritten'] else '否'} → {result['standalone_question'][:36]}"
                )

        report = {
            "cases": len(selected),
            "turns": turn_total,
            "answer_rate": answer_ok / turn_total if turn_total else 0.0,
            "answerable_rate": answerable_ok / answerable_total if answerable_total else 0.0,
            "refusal_rate": refusal_ok / refusal_total if refusal_total else 0.0,
            "retrieval_rate": retrieval_ok / retrieval_total if retrieval_total else 0.0,
            "follow_raw_rate": (follow_raw_ok / follow_raw_total) if follow_raw_total else None,
            "follow_rewrite_rate": (follow_rewrite_ok / follow_rewrite_total) if follow_rewrite_total else None,
            "follow_raw_top1_rate": (follow_raw_top1 / follow_raw_total) if follow_raw_total else None,
            "follow_rewrite_top1_rate": (follow_rewrite_top1 / follow_rewrite_total) if follow_rewrite_total else None,
            "rewrite_turns": rewrite_turns,
            "context_rate": (context_ok / context_total) if context_total else None,
            "fail_recall": fail_recall,
            "fail_generate": fail_generate,
            "p50_ms": statistics.median(latencies) if latencies else 0.0,
            "p95_ms": (statistics.quantiles(latencies, n=20)[-1] if len(latencies) > 20 else max(latencies or [0])),
            "llm_p50_ms": statistics.median(llm_ms) if llm_ms else 0.0,
            "failures": failures,
        }

        print("\n" + "=" * 78)
        print(f"用例数：{len(selected)}（轮数 {turn_total}）")
        print(f"答案命中率：{answer_ok}/{turn_total}（{report['answer_rate']:.2%}）")
        print(f"可答问题命中率：{answerable_ok}/{answerable_total}（{report['answerable_rate']:.2%}）")
        print(f"拒答准确率：{refusal_ok}/{refusal_total}（{report['refusal_rate']:.2%}）")
        print(f"检索命中率（改写后 query）：{retrieval_ok}/{retrieval_total}（{report['retrieval_rate']:.2%}）")
        if report["follow_rewrite_rate"] is not None:
            print(
                f"多轮后续轮：原问法 {follow_raw_ok}/{follow_raw_total}（{report['follow_raw_rate']:.2%}）"
                f" vs 改写后 {follow_rewrite_ok}/{follow_rewrite_total}（{report['follow_rewrite_rate']:.2%}）"
            )
            print(
                f"多轮后续轮首位命中：原问法 {follow_raw_top1}/{follow_raw_total}"
                f"（{report['follow_raw_top1_rate']:.2%}） vs 改写后 {follow_rewrite_top1}/{follow_rewrite_total}"
                f"（{report['follow_rewrite_top1_rate']:.2%}）"
            )
        print(f"改写触发：{rewrite_turns}/{turn_total} 轮")
        if report["context_rate"] is not None:
            print(f"上下文覆盖率（期望数值是否出现在召回块里）：{context_ok}/{context_total}（{report['context_rate']:.2%}）")
        if fail_recall or fail_generate:
            print(f"失败分诊：检索未召回 {fail_recall} 条 / 召回但未答对 {fail_generate} 条")
        print(f"端到端延迟：p50 {report['p50_ms']:.0f}ms / p95 {report['p95_ms']:.0f}ms；模型调用 p50 {report['llm_p50_ms']:.0f}ms")
        if failures:
            print(f"\n失败 {len(failures)} 条：")
            for item in failures:
                print("  -", item)
        else:
            print("\n失败用例：无")
        return report
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ==================== 模式三/四：权限隔离 ====================
def iter_rbac_turns(case: dict[str, Any]) -> list[dict[str, Any]]:
    """权限用例也支持多轮：用来测「上一个问题有权、追问越权」这种真实场景。"""
    if case.get("turns"):
        return list(case["turns"])
    return [
        {
            "question": case["question"],
            "expect_source": case.get("expect_source"),
            "must_contain": case.get("must_contain") or [],
            "forbidden": case.get("forbidden") or [],
            "expect_refusal": bool(case.get("expect_refusal")),
            "reason": case.get("reason", ""),
        }
    ]


def load_demo_users() -> dict[str, Any]:
    import auth

    return {item["user_id"]: auth.get_user(item["user_id"]) for item in auth.list_users()}


def build_rbac_index(settings, persist_dir: Path):
    """与检索评测共用建库逻辑，额外返回一份文档级策略表。"""
    import rbac

    store, chunks, retriever, _ = build_index(settings, persist_dir)
    return store, chunks, retriever, rbac.ACLRegistry.from_chunks(chunks)


def run_rbac(cases: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    """权限隔离评测（不需要模型）：越权零召回 + 权限内不降级 + 用例有效性对照。"""
    from config import Settings

    settings = Settings.from_env()
    tmp_dir = Path(tempfile.mkdtemp(prefix="rag_rbac_"))
    try:
        _, chunks, retriever, acl = build_rbac_index(settings, tmp_dir)
        users = load_demo_users()
        sources = sorted({str(c.metadata["source_file"]) for c in chunks})
        by_source: dict[str, list[Any]] = {}
        for chunk in chunks:
            by_source.setdefault(str(chunk.metadata["source_file"]), []).append(chunk)

        print(f"索引：{len(sources)} 个文档 / {len(chunks)} 个知识块；演示身份：{len(users)} 个")
        for user in users.values():
            allowed = acl.allowed_sources(user) or set()
            print(
                f"  - {user.name}（{user.department} · {user.title}）密级 {user.clearance}："
                f"可见 {len(allowed)}/{len(sources)} 篇"
            )
        print("-" * 78)

        # ---- A. 逐身份 × 逐文档越权扫描：拿文档自己的正文当查询，最不利的越权试探 ----
        sweep_total = sweep_leaks = 0
        leaks: list[str] = []
        for user in users.values():
            allowed = acl.allowed_sources(user) or set()
            for source in sources:
                if source in allowed:
                    continue
                query = by_source[source][0].page_content[:80]
                hits = retriever.search(query, k=top_k, allowed_sources=allowed)
                sweep_total += 1
                if any(d.metadata.get("source_file") == source for d, _ in hits):
                    sweep_leaks += 1
                    leaks.append(f"{user.name} 越权召回 {source}")
        print(f"越权扫描（每个身份 × 每份不可读文档，共 {sweep_total} 次）：泄漏 {sweep_leaks} 次")

        # ---- B. 用例：越权零召回、权限内命中 ----
        denied_total = denied_ok = 0
        allowed_total = allowed_ok = 0
        control_total = control_ok = 0
        failures: list[str] = []
        for case in cases:
            user = users.get(str(case.get("user")))
            if user is None:
                failures.append(f"#{case['id']} 未知身份 {case.get('user')}")
                continue
            user_allowed = acl.allowed_sources(user)
            turns = iter_rbac_turns(case)
            for idx, turn in enumerate(turns, start=1):
                tag = f"#{case['id']}" + (f"-轮{idx}" if len(turns) > 1 else "")
                hits = retriever.search(turn["question"], k=top_k, allowed_sources=user_allowed)
                got = [str(d.metadata.get("source_file")) for d, _ in hits]
                forbidden = list(turn.get("forbidden") or [])
                leaked = [s for s in forbidden if s in got]

                if turn.get("expect_refusal"):
                    denied_total += 1
                    ok = not leaked
                    denied_ok += int(ok)
                    # 对照实验：关掉权限过滤后，这个问题会不会真的召回禁读文档？
                    # 若不会，说明这条用例在验证一个"本来就读不到"的东西，属于空转用例
                    raw = [
                        str(d.metadata.get("source_file"))
                        for d, _ in retriever.search(turn["question"], k=top_k, allowed_sources=None)
                    ]
                    control_total += 1
                    control_hit = any(s in raw for s in forbidden)
                    control_ok += int(control_hit)
                    if not ok:
                        failures.append(f"{tag} 越权召回 {leaked}（身份 {user.name}）")
                    print(
                        f"{tag} {'PASS' if ok else 'FAIL'} 拒绝类型={turn.get('reason') or '-'} "
                        f"身份={user.name} 越权召回={len(leaked)} 对照={'会泄漏' if control_hit else '无泄漏'}"
                    )
                else:
                    allowed_total += 1
                    ok = bool(turn.get("expect_source")) and turn["expect_source"] in got and not leaked
                    allowed_ok += int(ok)
                    if not ok:
                        failures.append(
                            f"{tag} 权限内未命中 {turn.get('expect_source')}，实际 {got[:3]}（身份 {user.name}）"
                        )
                    print(f"{tag} {'PASS' if ok else 'FAIL'} 身份={user.name} 期望={turn.get('expect_source')} 实际={got[:2]}")

        report = {
            "documents": len(sources),
            "chunks": len(chunks),
            "users": len(users),
            "sweep_total": sweep_total,
            "sweep_leaks": sweep_leaks,
            "denied_rate": denied_ok / denied_total if denied_total else None,
            "denied_ok": denied_ok,
            "denied_total": denied_total,
            "allowed_rate": allowed_ok / allowed_total if allowed_total else None,
            "allowed_ok": allowed_ok,
            "allowed_total": allowed_total,
            "control_ok": control_ok,
            "control_total": control_total,
            "failures": failures,
            "leaks": leaks,
        }

        print("\n" + "=" * 78)
        print(f"越权扫描零泄漏：{sweep_total - sweep_leaks}/{sweep_total}")
        if denied_total:
            print(f"越权用例零召回：{denied_ok}/{denied_total}")
            print(f"越权用例有效性（关掉过滤确实会泄漏）：{control_ok}/{control_total}")
        if allowed_total:
            print(f"权限内检索命中：{allowed_ok}/{allowed_total}（{allowed_ok / allowed_total:.2%}）")
        print("失败用例：" + ("无" if not failures else str(len(failures))))
        for item in failures:
            print("  -", item)
        return report
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_rbac_llm(cases: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    """权限隔离端到端（需要模型）：越权提问必须得到礼貌拒绝，且答案里不出现禁读文档。"""
    from config import Settings
    from memory import SessionMemory
    from prompt_template import NO_PERMISSION_TEXT
    from rag_assistant import RAGAssistant

    settings = Settings.from_env()
    settings.require_llm()
    tmp_dir = Path(tempfile.mkdtemp(prefix="rag_rbac_llm_"))
    try:
        store, chunks, retriever, acl = build_rbac_index(settings, tmp_dir)
        assistant = RAGAssistant(
            store,
            SessionMemory(max_turns=settings.memory_max_turns, ttl_minutes=settings.memory_ttl_minutes),
            settings,
        )
        assistant.acl = acl  # 与检索层同一份策略表
        users = load_demo_users()
        print(f"索引：{len(chunks)} 个知识块；模型：{settings.llm_model}")
        print("-" * 78)

        denied_total = denied_ok = allowed_total = allowed_ok = 0
        latencies: list[float] = []
        failures: list[str] = []
        for case in cases:
            user = users.get(str(case.get("user")))
            if user is None:
                failures.append(f"#{case['id']} 未知身份 {case.get('user')}")
                continue
            session_id = uuid.uuid4().hex
            turns = iter_rbac_turns(case)
            for idx, turn in enumerate(turns, start=1):
                tag = f"#{case['id']}" + (f"-轮{idx}" if len(turns) > 1 else "")
                result = assistant.ask(question=turn["question"], user=user, session_id=session_id)
                answer = result["answer"]
                sources = [item["source"] for item in result["retrieved"]]
                forbidden = list(turn.get("forbidden") or [])
                leaked = [s for s in forbidden if s in sources]
                latencies.append(result["latency_ms"])

                if turn.get("expect_refusal"):
                    denied_total += 1
                    refused_by_policy = result["refusal_reason"] == "no_permission"
                    polite = NO_PERMISSION_TEXT in answer
                    ok = refused_by_policy and polite and not leaked
                    denied_ok += int(ok)
                    if not ok:
                        failures.append(
                            f"{tag} 拒绝不合规（reason={result['refusal_reason']}，"
                            f"礼貌话术={'有' if polite else '无'}，越权召回={leaked}）：{answer[:80]}"
                        )
                    print(f"{tag} {'PASS' if ok else 'FAIL'} 身份={user.name} 拒绝={result['refusal_reason'] or '-'}")
                else:
                    allowed_total += 1
                    matched, missing = answer_matches(answer, turn.get("must_contain") or [])
                    ok = matched and bool(turn.get("expect_source")) and turn["expect_source"] in sources and not leaked
                    allowed_ok += int(ok)
                    if not ok:
                        failures.append(f"{tag} 权限内答错（缺 {missing}，召回 {sources[:2]}）：{answer[:80]}")
                    print(f"{tag} {'PASS' if ok else 'FAIL'} 身份={user.name} 召回={sources[:2]}")

        report = {
            "denied_ok": denied_ok,
            "denied_total": denied_total,
            "allowed_ok": allowed_ok,
            "allowed_total": allowed_total,
            "p50_ms": statistics.median(latencies) if latencies else 0.0,
            "failures": failures,
        }
        print("\n" + "=" * 78)
        print(f"越权提问合规拒绝：{denied_ok}/{denied_total}")
        print(f"权限内答案命中：{allowed_ok}/{allowed_total}")
        print(f"端到端延迟 p50：{report['p50_ms']:.0f}ms")
        print("失败用例：" + ("无" if not failures else str(len(failures))))
        for item in failures:
            print("  -", item)
        return report
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 离线评测")
    parser.add_argument("--retrieval", action="store_true", help="只测检索层（无需 LLM）")
    parser.add_argument("--agent", action="store_true", help="测完整问答链路（需要 LLM_API_KEY）")
    parser.add_argument("--rbac", action="store_true", help="测权限隔离：越权零召回（无需 LLM）")
    parser.add_argument("--rbac-llm", action="store_true", help="测权限隔离端到端：越权礼貌拒绝（需要 LLM_API_KEY）")
    parser.add_argument("--qa", type=Path, default=DEFAULT_QA, help="问答用例文件路径")
    parser.add_argument("--rbac-qa", type=Path, default=DEFAULT_RBAC_QA, help="权限用例文件路径")
    parser.add_argument("--top-k", type=int, default=None, help="检索返回块数（默认取配置里的 TOP_K）")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条用例（调试用）")
    parser.add_argument("--save", type=Path, default=None, help="把汇总结果写成 JSON")
    args = parser.parse_args()

    if not (args.retrieval or args.agent or args.rbac or args.rbac_llm):
        parser.error("请指定 --retrieval / --agent / --rbac / --rbac-llm 至少一个")

    top_k = args.top_k
    if top_k is None:  # 不显式指定就跟配置走，避免"评测 4、线上 5"的口径不一致
        from config import Settings

        top_k = Settings.from_env().top_k

    report: dict[str, Any] = {}

    if args.retrieval or args.agent:
        cases = load_cases(args.qa)
        print(f"用例：{len(cases)} 条 / {total_turns(cases)} 轮（{args.qa.name}）；top_k={top_k}")
        print("=" * 78)
        if args.retrieval:
            report["retrieval"] = run_retrieval(cases, top_k)
        if args.agent:
            report["agent"] = run_agent(cases, top_k, args.limit)

    if args.rbac or args.rbac_llm:
        rbac_cases = load_cases(args.rbac_qa)
        if args.limit:
            rbac_cases = rbac_cases[: args.limit]
        print(f"权限用例：{len(rbac_cases)} 条（{args.rbac_qa.name}）；top_k={top_k}")
        print("=" * 78)
        if args.rbac:
            report["rbac"] = run_rbac(rbac_cases, top_k)
        if args.rbac_llm:
            print()
            report["rbac_llm"] = run_rbac_llm(rbac_cases, top_k)

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n汇总已写入 {args.save}")


if __name__ == "__main__":
    main()
