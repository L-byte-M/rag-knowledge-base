"""本地向量化：BGE 中文小模型 + 查询侧指令前缀。

为什么不用云端 embedding：
1. 知识库文档里有内部制度，量化 demo 也要避免数据出内网；
2. bge-small-zh-v1.5 只有约 95MB，CPU 单条编码 10ms 量级，够用；
3. 检索侧与索引侧共用同一个模型实例，避免"两边模型不一致导致向量空间错位"。
"""

from __future__ import annotations

from typing import Sequence

from langchain_core.embeddings import Embeddings


class BGEEmbeddings(Embeddings):
    """包装 sentence-transformers，实现 LangChain 的 Embeddings 协议。

    与直接用 HuggingFaceEmbeddings 的区别：BGE 官方要求**只给查询**加指令前缀
    （"为这个句子生成表示以用于检索相关文章："），文档侧不加。LangChain 的
    封装做不到查询/文档区分，因此这里自己实现。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        device: str = "cpu",
        query_instruction: str = "为这个句子生成表示以用于检索相关文章：",
        batch_size: int = 32,
    ) -> None:
        # 延迟导入：没装 torch 也能 import 本模块（评测的纯切分逻辑不需要它）
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)
        self._query_instruction = query_instruction
        self._batch_size = batch_size

    @property
    def dimension(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(
            [self._query_instruction + text],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()
