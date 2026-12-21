"""追问改写（condense question）：把"那这个呢"变成可独立检索的问题。

两段式设计：
1. **启发式判断要不要改写**——大多数问题是完整的，没必要每次都多花一次 LLM 调用；
2. **需要时才调模型改写**——只用历史里的用户问题做条件，不让助手的历史回答参与改写，
   避免把上一轮可能的错误带进这一轮的检索词。
"""

from __future__ import annotations

import re
import time

# 指代、追问、切换话题的典型信号
FOLLOW_UP_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"^(那|那么|这|这个|这样|它|他|她|他们|她们)", "以指代词开头"),
    (r"(呢|还有呢|再说说|接着)[？?]?\s*$", "省略式追问（…呢）"),
    (r"(换成|改成|再看|另一个|其他|别的|其他版本|另一个版本)", "切换对象或版本"),
    (r"^(为什么|具体|详细|展开|举个例子|怎么算|怎么申请|多久|多少钱|几个人|几天)[？?]?$", "极简追问"),
    (r"(上面|刚才|前面|之前|前者|后者|该版本|这个版本|这两个|这些)", "回指上文内容"),
)

_SHORT_QUESTION_CHARS = 10


class QueryRewriter:
    """基于对话历史的查询改写器。"""

    def __init__(self, client, model: str, temperature: float = 0.0, timeout: float = 30.0) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    # ---------------- 是否需要改写 ----------------
    @staticmethod
    def should_rewrite(question: str, history: list) -> tuple[bool, str]:
        """返回 (是否改写, 原因)。history 为空时永不改写。"""
        if not history:
            return False, "首轮提问"
        text = question.strip()
        if not text:
            return False, "空问题"
        for pattern, reason in FOLLOW_UP_PATTERNS:
            if re.search(pattern, text):
                return True, reason
        if len(text) <= _SHORT_QUESTION_CHARS:
            return True, f"问题过短（≤{_SHORT_QUESTION_CHARS} 字）"
        return False, "问题已可独立检索"

    # ---------------- 执行改写 ----------------
    @staticmethod
    def format_history(history: list, limit: int = 3) -> str:
        """把最近 N 轮压成改写用的上下文，助手回答只保留前 60 字。"""
        lines: list[str] = []
        for turn in history[-limit:]:
            question = getattr(turn, "question", "")
            standalone = getattr(turn, "standalone", question)
            answer = getattr(turn, "answer", "")[:60]
            lines.append(f"用户：{question}\n助手：{answer}")
            if standalone and standalone != question:
                lines.append(f"（该问实际指：{standalone}）")
        return "\n".join(lines)

    def rewrite(self, question: str, history: list) -> tuple[str, float]:
        """调用模型改写，返回 (改写后的问题, 耗时毫秒)。失败时降级为原问题。"""
        from prompt_template import CONDENSE_SYSTEM, CONDENSE_TEMPLATE

        start = time.perf_counter()
        prompt = CONDENSE_TEMPLATE.format(history=self.format_history(history), question=question)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": CONDENSE_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=120,
                timeout=self.timeout,
            )
            text = (response.choices[0].message.content or "").strip()
        except Exception:
            # 改写失败不能拖垮整条问答链路，退化为原问题检索
            return question, (time.perf_counter() - start) * 1000

        cleaned = _clean_rewrite(text, fallback=question)
        return cleaned, (time.perf_counter() - start) * 1000


def _clean_rewrite(text: str, fallback: str) -> str:
    """清理模型输出：去引号/前缀/换行，异常长或异常短时回退原问题。"""
    if not text:
        return fallback
    first_line = text.splitlines()[0].strip()
    first_line = re.sub(r"^(改写后的问题|改写结果|独立问题)[:：]\s*", "", first_line)
    first_line = first_line.strip("“”\"'「」` 　")
    if len(first_line) < 4 or len(first_line) > 120:
        return fallback
    return first_line
