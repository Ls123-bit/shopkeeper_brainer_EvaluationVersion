"""评测前置自检：验证 .env 已填真实值且外部依赖连通。

只打印 ✓/✗ 与简短原因，绝不打印任何密钥/IP 等敏感值。
用法（仓库根目录）：python -m evals.check_env
"""
from __future__ import annotations

import os
import re

from evals import config  # 导入即加载 knowledge/.env

_PLACEHOLDER = re.compile(r"<[A-Z_]+>|sk-xxxx")


def _value_ok(var: str) -> bool:
    v = os.getenv(var, "")
    return bool(v.strip()) and not _PLACEHOLDER.search(v)


def check_vars() -> list[tuple[str, bool]]:
    names = [
        "OPENAI_API_KEY", "MILVUS_URL", "MONGO_URL",
        "MINIO_ENDPOINT", "MINIO_ACCESS_KEY", "MINIO_SECRET_KEY",
    ]
    return [(n, _value_ok(n)) for n in names]


def check_dashscope() -> tuple[bool, str]:
    try:
        from openai import OpenAI

        client = OpenAI(base_url=os.getenv("OPENAI_API_BASE"), api_key=os.getenv("OPENAI_API_KEY"))
        resp = client.chat.completions.create(
            model=config.EVAL_JUDGE_MODEL,
            messages=[{"role": "user", "content": "只回复两个字符: OK"}],
            max_tokens=8,
        )
        text = (resp.choices[0].message.content or "").strip()
        return True, f"model={config.EVAL_JUDGE_MODEL} reply={text[:10]!r}"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:100]}"


def check_milvus() -> tuple[bool, str]:
    import socket
    from urllib.parse import urlparse

    # TCP 层预检：区分「服务没起/网络不通」和「Milvus 返回错误」
    parsed = urlparse(os.getenv("MILVUS_URL", ""))
    host, port = parsed.hostname, parsed.port or 19530
    try:
        with socket.create_connection((host, port), timeout=5):
            tcp = "TCP可达"
    except OSError as e:
        return False, f"TCP不可达({host}:***): {type(e).__name__}"
    try:
        from pymilvus import MilvusClient

        client = MilvusClient(uri=os.getenv("MILVUS_URL"), timeout=8)
        names = client.list_collections()
        counts = {}
        for n in [os.getenv("CHUNKS_COLLECTION"), os.getenv("ITEM_NAME_COLLECTION")]:
            if n and n in names:
                counts[n] = client.get_collection_stats(n).get("row_count")
        return True, f"{tcp} collections={len(names)} 行数={counts}"
    except Exception as e:
        return False, f"{tcp} 但 Milvus 报错: {type(e).__name__}: {str(e)[:80]}"


def check_mongo() -> tuple[bool, str]:
    try:
        from knowledge.utils.client.storage_clients import StorageClients

        db = StorageClients.get_mongo_db()
        db.client.admin.command("ping")
        return True, f"db={os.getenv('MONGO_DB_NAME')}"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:100]}"


def check_minio() -> tuple[bool, str]:
    try:
        from knowledge.utils.client.storage_clients import StorageClients

        client = StorageClients.get_minio_client()
        bucket = os.getenv("MINIO_BUCKET_NAME", "")
        exists = client.bucket_exists(bucket)
        return exists, f"bucket={bucket} 存在" if exists else f"bucket={bucket} 不存在"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:100]}"


def main() -> None:
    print("== .env 占位符检查 ==")
    all_ok = True
    for name, ok in check_vars():
        print(f"  {'✓' if ok else '✗'} {name}")
        all_ok &= ok
    if not all_ok:
        print("存在未填写/仍为占位符的变量，请先补全 knowledge/.env")
        raise SystemExit(1)

    print("== 外部依赖连通性 ==")
    for label, fn in [
        ("DashScope", check_dashscope),
        ("Milvus", check_milvus),
        ("MongoDB", check_mongo),
        ("MinIO", check_minio),
    ]:
        ok, msg = fn()
        print(f"  {'✓' if ok else '✗'} {label} {msg}")
        all_ok &= ok
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
