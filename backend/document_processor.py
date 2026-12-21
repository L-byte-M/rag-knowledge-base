"""文档解析与切分：Markdown / 纯文本 / PDF → 带结构与元数据的知识块。

核心取舍：**先按标题切段，再按长度切块**，并且把"标题路径"写进每个块的开头。
原因是制度类文档里有大量小节（"2.1 年假"、"P1 严重"），如果只按固定长度切，
一个块可能同时包含年假和病假，检索到后模型容易串用；而把标题直接拼进正文，
既让向量带上层级语义，也让答案可以引用到「文档 > 章节」这一级来源。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# YAML 风格前置元数据：department 声明归口部门，classification 声明密级，
# allowed_departments / allowed_roles / allowed_groups 声明可读范围（留空 = 受密级约束的全员可读）
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def tablize(text: str) -> str:
    """把 Markdown 表格逐行改写成"字段：值；字段：值"的自然语言。

    评测里真实踩到的坑：制度文档的规格全在表格里，整块表格喂给 bge-small 时
    向量几乎无区分度——"专业版多少钱"这类问题，表格块的排名在 10 名开外，
    答案只能回"未找到相关内容"。按行摊平后，每一行都是"版本 + 价格 + 上限"的
    自解释句子，向量和 BM25 都能命中，模型也能直接摘数值。
    """
    lines = text.splitlines()
    out: list[str] = []
    idx = 0
    while idx < len(lines):
        # 表头 + 分隔行 才算表格，避免把普通竖线文本误判
        if _TABLE_ROW_RE.match(lines[idx]) and idx + 1 < len(lines) and _TABLE_SEP_RE.match(lines[idx + 1]):
            header = _cells(lines[idx])
            idx += 2
            while idx < len(lines) and _TABLE_ROW_RE.match(lines[idx]):
                cells = _cells(lines[idx])
                if len(cells) >= 2 and cells[0]:
                    body = "；".join(
                        f"{header[pos]} {value}" if pos < len(header) and header[pos] else value
                        for pos, value in enumerate(cells[1:], start=1)
                    )
                    out.append(f"- {cells[0]}：{body}")
                idx += 1
            continue
        out.append(lines[idx])
        idx += 1
    return "\n".join(out)


def parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    """剥离 ``---`` 包裹的元数据，返回 (元数据字典, 正文)。"""
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, raw[match.end():]


def split_sections(body: str) -> list[tuple[str, str]]:
    """按 Markdown 标题切段，返回 [(标题路径, 段落正文), ...]。

    标题栈保证子标题能带上父标题，例如 "员工手册 > 2. 休假制度 > 2.1 年假"。
    标题之前的导语内容也会单独成段，标题路径为空。
    """
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    current_path = ""

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append((current_path, text))

    for line in body.splitlines():
        heading = _HEADING_RE.match(line)
        if heading:
            flush()
            buffer = []
            level = len(heading.group(1))
            title = heading.group(2)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_path = " > ".join(title_ for _, title_ in stack)
        else:
            buffer.append(line)
    flush()
    return sections


def _read_pdf(path: Path) -> str:
    """PDF 按页提取文本，页边界用标题标记，便于之后保留页码信息。"""
    import pdfplumber

    pages: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            pages.append(f"## 第 {page_no} 页\n{text}")
    return "\n\n".join(pages)


def load_document(path: Path) -> tuple[str, dict[str, str]]:
    """读取单个文件，返回 (正文, 文件级元数据)。"""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"不支持的文件类型：{suffix}（支持 {sorted(SUPPORTED_SUFFIXES)}）")

    raw = _read_pdf(path) if suffix == ".pdf" else path.read_text(encoding="utf-8", errors="ignore")
    meta, body = parse_frontmatter(raw)
    meta.setdefault("department", "通用")
    return body, meta


def split_file(path: Path, chunk_size: int = 700, chunk_overlap: int = 100) -> list[Document]:
    """把单个文件切成知识块，块正文带标题上下文。"""
    body, meta = load_document(path)
    doc_title = path.stem
    body = tablize(body)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "！", "？", "，", " ", ""],
    )

    chunks: list[Document] = []
    for section_path, section_text in split_sections(body):
        for piece in splitter.split_text(section_text):
            content = f"【{doc_title}｜{section_path or '正文'}】\n{piece}".strip()
            chunks.append(
                Document(
                    page_content=content,
                    metadata={
                        "source_file": path.name,
                        "department": meta["department"],
                        # 密级与 ACL 跟着块一起入库：权限判定的唯一数据源是文档自身声明的策略，
                        # 不依赖任何外部配置表，新增文档时不会出现"文档有、权限表没登记"的漏网
                        "classification": meta.get("classification", "internal"),
                        "allowed_departments": meta.get("allowed_departments", ""),
                        "allowed_roles": meta.get("allowed_roles", ""),
                        "allowed_groups": meta.get("allowed_groups", ""),
                        "section": section_path or doc_title,
                        "chunk_id": len(chunks),
                        "char_len": len(content),
                        "_prefix_len": len(content) - len(piece),
                    },
                )
            )
    return chunks


def load_all_documents(docs_dir: Path, chunk_size: int = 700, chunk_overlap: int = 100) -> list[Document]:
    """递归读取目录下所有受支持的文件并切块。"""
    docs_dir = Path(docs_dir)
    if not docs_dir.exists():
        raise FileNotFoundError(f"知识库目录不存在：{docs_dir}")

    all_chunks: list[Document] = []
    for path in sorted(docs_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            all_chunks.extend(split_file(path, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    if not all_chunks:
        raise ValueError(f"{docs_dir} 下没有可索引的文档（支持 {sorted(SUPPORTED_SUFFIXES)}）")
    return all_chunks


def iter_supported_files(docs_dir: Path) -> Iterable[Path]:
    """列出目录下所有受支持的文件，供健康检查展示。"""
    docs_dir = Path(docs_dir)
    return (p for p in sorted(docs_dir.rglob("*")) if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
