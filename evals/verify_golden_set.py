"""golden set 校验脚本：新增/修改用例后先跑这个，再评测。

校验项：
1. EvalCase schema 合法；
2. id 唯一；
3. gold_chunks 逐条能在对应语料中子串命中（命中不了会导致检索层指标恒为 0，
   多半是抄写原文有出入）。

用法（仓库根目录）：
    python -m evals.verify_golden_set
    python -m evals.verify_golden_set --set evals/golden_set/golden_set_v2.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals import config
from evals.schema import EvalCase

# 评测集覆盖的语料与本地 chunks 源（新增语料域时在这里登记一行）
CORPUS_FILES: dict[str, str] = {
    "RS-12": r"knowledge\temp_data\20260902\b07807c7\chunks.json",
    "HUAWEI": r"knowledge\temp_data\20260407\3e4c8db7\chunks.json",
    "H3C": r"knowledge\temp_data\20260407\cb867ccd\chunks.json",
    "HAK": r"knowledge\temp_data\20260408\d3b5b309\chunks.json",
}


def _corpus_key(source_doc: str) -> str:
    if "MateStation" in source_doc:
        return "HUAWEI"
    for key in CORPUS_FILES:
        if key in source_doc:
            return key
    raise KeyError(f"source_doc 无法映射到语料: {source_doc!r}（请在 verify_golden_set.CORPUS_FILES 登记）")


def verify(golden_set_path: str) -> tuple[int, list[str]]:
    """返回 (用例数, 错误列表)；错误列表非空即校验不通过。"""
    errors: list[str] = []
    raw = json.loads(Path(golden_set_path).read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(item) for item in raw]

    ids = [c.id for c in cases]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        errors.append(f"重复 id: {dup}")

    corpus_pool: dict[str, str] = {}
    for c in cases:
        if not c.gold_chunks:
            continue  # 合成题等无 gold 标注的用例：跳过语料映射与命中校验
        try:
            key = _corpus_key(c.source_doc)
        except KeyError as e:
            errors.append(str(e))
            continue
        if key not in corpus_pool:
            path = config.REPO_ROOT / CORPUS_FILES[key]
            corpus_pool[key] = "\n".join(
                chunk.get("content", "") for chunk in json.loads(path.read_text(encoding="utf-8"))
            ).lower()
        for g in c.gold_chunks:
            if g.strip().lower() not in corpus_pool[key]:
                errors.append(f"[{c.id}] gold 片段无法在语料中命中: {g[:40]!r}")
    return len(cases), errors


def main() -> None:
    parser = argparse.ArgumentParser(description="golden set 校验")
    parser.add_argument("--set", dest="golden_set",
                        default=str(config.GOLDEN_SET_DIR / "golden_set_v1.json"),
                        help="评测集 JSON 路径")
    args = parser.parse_args()
    n, errors = verify(args.golden_set)
    for e in errors:
        print("✗", e)
    if errors:
        raise SystemExit(1)
    print(f"✓ {args.golden_set}: {n} 条用例全部通过校验")


if __name__ == "__main__":
    main()
