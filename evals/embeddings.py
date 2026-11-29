"""BGE-M3 → Ragas 评测 embedding 适配器。

ragas 0.4.4 新版 embedding 接口是 BaseRagasEmbedding（embed_text / aembed_text），
这里直接子类化实现，取 BGEM3EmbeddingFunction 的稠密向量输出（忽略稀疏向量），
供 AnswerRelevancy 等指标把「回答 / 生成的反问题」转向量算相似度。
"""
from __future__ import annotations

import threading
from typing import Any, List

from ragas.embeddings import BaseRagasEmbedding

from evals import config  # noqa: F401  导入即加载 knowledge/.env（AIClients 依赖其中的模型路径）
from knowledge.utils.client.ai_clients import AIClients

_lock = threading.Lock()
_embedder: "BgeM3RagasEmbedding | None" = None


class BgeM3RagasEmbedding(BaseRagasEmbedding):
    """把项目已有的 BGE-M3 懒加载单例适配为 ragas 评测 embedding（稠密向量）。"""

    def __init__(self):
        # 复用主工程客户端工厂（BGE_M3_PATH / BGE_DEVICE / BGE_FP16）
        self._ef = AIClients.get_bge_m3_client()

    def embed_text(self, text: str, **kwargs: Any) -> List[float]:
        # 与主工程 embedding_util.generate_bge_m3_hybrid_vectors 同款调用方式
        result = self._ef.encode_documents([text])
        return result["dense"][0].tolist()

    async def aembed_text(self, text: str, **kwargs: Any) -> List[float]:
        # torch 推理本身同步执行，无需再异步化
        return self.embed_text(text)


def get_eval_embeddings() -> BgeM3RagasEmbedding:
    """进程级单例：避免重复把 BGE-M3 加载进显存。"""
    global _embedder
    with _lock:
        if _embedder is None:
            _embedder = BgeM3RagasEmbedding()
    return _embedder


# ==================== 老版接口适配（TestsetGenerator 等遗留 API 用） ====================

def get_legacy_embeddings():
    """老版 BaseRagasEmbeddings 适配（embed_documents/embed_query 四方法）。

    ragas 0.4.4 的 TestsetGenerator 仍走老版接口；BGE-M3 推理同步执行，
    异步方法直接委托同步实现。
    """
    from ragas.embeddings.base import BaseRagasEmbeddings
    from knowledge.utils.client.ai_clients import AIClients

    class BgeM3LegacyEmbeddings(BaseRagasEmbeddings):
        def __init__(self):
            from ragas.run_config import RunConfig

            self._ef = AIClients.get_bge_m3_client()
            self.run_config = RunConfig()  # 基类 embed_texts 会引用，框架注入前先给默认值

        def _dense(self, texts):
            return [v.tolist() for v in self._ef.encode_documents(texts)["dense"]]

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            return self._dense(texts)

        def embed_query(self, text: str) -> List[float]:
            return self._dense([text])[0]

        async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
            return self.embed_documents(texts)

        async def aembed_query(self, text: str) -> List[float]:
            return self.embed_query(text)

    return BgeM3LegacyEmbeddings()
