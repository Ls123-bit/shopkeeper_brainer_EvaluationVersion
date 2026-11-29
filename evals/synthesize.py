"""M4：TestsetGenerator 合成评测集（从本地 chunks 语料自动生成中文 QA）。

用法（仓库根目录）：
    python -m evals.synthesize --size 10
产物：
    evals/golden_set/golden_set_v2_synthetic.json（EvalCase 列表，tags=['synthetic']）

说明：
- 语料来自本地 chunks.json（verify_golden_set.CORPUS_FILES 登记的四份文档），不依赖 Milvus；
- 合成题没有 gold chunk 标注：检索层指标（gold命中/Recall/MRR）对它们不可用（记 None），
  只评生成层四件套；评测方式与手工集完全一致（--set 指定本文件即可）；
- ragas 0.4.4 的 TestsetGenerator 走老版接口：LLM 用 LangchainLLMWrapper(ChatOpenAI)，
  embedding 用 BgeM3 老版适配器（见 evals/embeddings.py get_legacy_embeddings）。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from evals import config
from evals.verify_golden_set import CORPUS_FILES

_MIN_CHUNK_CHARS = 50  # 封面/目录等过短的块不参与合成


def load_docs():
    """把四份语料的 chunk 读成 LangChain Document 列表。"""
    from langchain_core.documents import Document

    docs = []
    for rel in CORPUS_FILES.values():
        path = config.REPO_ROOT / rel
        for chunk in json.loads(path.read_text(encoding="utf-8")):
            content = (chunk.get("content") or "").strip()
            if len(content) < _MIN_CHUNK_CHARS:
                continue
            docs.append(Document(
                page_content=content,
                metadata={"title": chunk.get("title", ""), "file_title": chunk.get("file_title", "")},
            ))
    return docs


def synthesize(size: int) -> list[dict]:
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper
    from ragas.testset import TestsetGenerator

    from evals.embeddings import get_legacy_embeddings

    llm = LangchainLLMWrapper(ChatOpenAI(
        model=os.getenv("LLM_DEFAULT_MODEL", "qwen-flash"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=os.getenv("OPENAI_API_BASE"),
        temperature=0,
        max_retries=6,  # 合成阶段几十个并发调用，DashScope 网络抖动必须兜住
    ))
    generator = TestsetGenerator(llm=llm, embedding_model=get_legacy_embeddings())

    docs = load_docs()
    print(f"语料 {len(docs)} 块 -> 合成 {size} 题（建图+生成，预计几分钟）...", flush=True)
    from ragas.run_config import RunConfig

    testset = generator.generate_with_langchain_docs(
        docs, testset_size=size, run_config=RunConfig(max_retries=6)
    )

    ds = testset.to_evaluation_dataset()
    rows = ds.to_list() if hasattr(ds, "to_list") else [s.model_dump() for s in ds]

    cases = []
    for row in rows:
        question = (row.get("user_input") or "").strip()
        if not question:
            continue
        cases.append({
            "id": f"syn-{len(cases) + 1:03d}",
            "question": question,
            "ground_truth": (row.get("reference") or row.get("ground_truth") or "").strip(),
            "gold_chunks": [],  # 合成题无 gold 标注：检索层指标记 None
            "source_doc": "合成评测集",
            "tags": ["synthetic"],
        })
    return cases


def main() -> None:
    import os

    parser = argparse.ArgumentParser(description="M4 合成评测集生成")
    parser.add_argument("--size", type=int, default=10, help="合成题数")
    parser.add_argument("--out", default=str(config.GOLDEN_SET_DIR / "golden_set_v2_synthetic.json"))
    args = parser.parse_args()

    cases = synthesize(args.size)
    out = Path(args.out)
    out.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {len(cases)} 条 -> {out}")


if __name__ == "__main__":
    main()
