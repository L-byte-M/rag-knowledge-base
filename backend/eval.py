"""离线评测：检索层（不需要模型）与端到端（需要模型）。

两种模式：

    python eval.py --retrieval      # 只测检索：hit@k、MRR、距离分布，无需 LLM
    python eval.py --agent          # 测完整链路：答案命中、拒答、多轮改写增益，需要 LLM

``--retrieval`` 会把**纯向量**与**混合检索**各跑一遍，直接给出两者的 hit@k 对照；
``--agent`` 则额外对比：多轮追问的后续轮，用「用户原话」与「改写后的独立问题」
分别检索，谁把正确文档捞出来——这就是"要不要做对话记忆 + 追问改写"的量化证据。

用例文件：``eval/qa.jsonl``，一行一条。字段：

    single   {"id":1,"type":"single","question":"...","expect_source":"员工手册.md","must_contain":["5"]}
    refusal  {"id":81,"type":"refusal","question":"...","must_contain":["未找到相关内容"],"answerable":false}
    multi    {"id":85,"type":"multi","turns":[{"question":"...","expect_source":"...","must_contain":[...]}, ...]}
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
                result = assistant.ask(question=question, session_id=session_id)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 离线评测")
    parser.add_argument("--retrieval", action="store_true", help="只测检索层（无需 LLM）")
    parser.add_argument("--agent", action="store_true", help="测完整问答链路（需要 LLM_API_KEY）")
    parser.add_argument("--qa", type=Path, default=DEFAULT_QA, help="用例文件路径")
    parser.add_argument("--top-k", type=int, default=4, help="检索返回块数")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条用例（调试用）")
    parser.add_argument("--save", type=Path, default=None, help="把汇总结果写成 JSON")
    args = parser.parse_args()

    if not args.retrieval and not args.agent:
        parser.error("请指定 --retrieval 或 --agent")

    cases = load_cases(args.qa)
    print(f"用例：{len(cases)} 条 / {total_turns(cases)} 轮（{args.qa.name}）")
    print("=" * 78)

    report: dict[str, Any] = {}
    if args.retrieval:
        report["retrieval"] = run_retrieval(cases, args.top_k)
    if args.agent:
        report["agent"] = run_agent(cases, args.top_k, args.limit)

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n汇总已写入 {args.save}")


if __name__ == "__main__":
    main()
