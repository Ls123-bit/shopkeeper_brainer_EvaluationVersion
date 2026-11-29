# -*- coding: utf-8 -*-
"""
补描述脚本：修复历史入库时因 qwen3-vl-flash 404 降级产生的 `![暂无图片描述](url)` 占位符。

工作内容：
  1. 从 Milvus(kb_chunks_v1) 拉取所有 content 含占位符的 chunk 行；
  2. 按 URL 文件名在本地 temp_data images 目录定位原图（MinIO 为私有桶，不可匿名直读）；
  3. 复用业务链路（AIClients.get_vlm_client + config.vl_model）为每张图生成中文标题描述，
     prompt 与 md_to_img_node._VLMSummarizer._summary_one 保持一致；
  4. 替换 chunk content 中的占位符 alt 文本（URL 保持不变），按 EmbeddingChunksNode 的方式
     用 BGE-M3 重新生成 dense/sparse 向量；
  5. 先把旧行完整快照备份到本地 JSON，再执行 Milvus delete(旧chunk_id) + insert(新行)；
  6. 同步回写本地过程文件（temp_data 各目录 chunks.json / *_new.md / temp_dir 的 chunks_vector_*.json），
     回写前生成 .bak 备份。

用法：
  python tools/backfill_image_desc.py                # dry-run：只生成描述并预览，不写任何数据
  python tools/backfill_image_desc.py --limit 2      # dry-run，只处理前 2 张图
  python tools/backfill_image_desc.py --execute      # 真正执行（Milvus + 本地文件）
  python tools/backfill_image_desc.py --execute --limit 2   # 小样本执行
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import argparse
import base64
import json
import re
import time
from collections import deque
from pathlib import Path

PROJECT_ROOT = Path(r"F:\agent\0CODE\shopkeeper_brainer")
KNOWLEDGE_ROOT = PROJECT_ROOT / "knowledge"

sys.path.insert(0, str(PROJECT_ROOT))
import os
os.chdir(KNOWLEDGE_ROOT)  # load_dotenv / 相对路径与业务运行目录保持一致

from dotenv import load_dotenv
load_dotenv()

PLACEHOLDER_RE = re.compile(
    r"!\[暂无图片描述\]\((.+?\.(?:jpe?g|png|gif|bmp|webp))\)"
)  # 允许 URL 内部出现 ')'（如文档名含括号），以图片扩展名后的 ')' 作为终结
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}


def build_desc_prompt(document_name: str, final_context: str) -> str:
    """与 md_to_img_node._VLMSummarizer._summary_one 的 prompt 保持一致"""
    return (
        f"任务：为Markdown文档中的图片生成一个简短的中文标题。\n"
        f"背景信息：\n"
        f"  1. 所属文档标题：\"{document_name}\"\n"
        f"  2. 图片上下文：{final_context}\n"
        f"请结合图片内容和上述上下文信息，"
        f"用中文简要总结这张图片的内容，"
        f"生成一个精准的中文标题摘要（不要包含“图片”二字，也不要重复完整产品型号名）。"
    )


def strip_think(text: str) -> str:
    return THINK_RE.sub("", text).strip()


class Backfiller:

    def __init__(self, execute: bool, limit: int, local_only: bool = False):
        self.execute = execute
        self.limit = limit
        self.local_only = local_only
        self.desc_by_url: dict = {}      # url -> 新描述
        self.failed_urls: dict = {}      # url -> 失败原因

        # ── 业务组件（与入库链路同一套单例）──
        from knowledge.processor.import_processor.config import ImportConfig
        from knowledge.utils.client.ai_clients import AIClients

        self.config = ImportConfig()
        self.vlm_client = AIClients.get_vlm_client()
        if not local_only:
            from pymilvus import MilvusClient
            self.milvus = MilvusClient(uri=os.environ["MILVUS_URL"])
            self.collection = os.environ["CHUNKS_COLLECTION"]

        # ── 本地图片索引: 文件名 -> 路径 ──
        self.local_images: dict = {}
        for base in (KNOWLEDGE_ROOT / "temp_data",
                     KNOWLEDGE_ROOT / "processor" / "import_processor" / "temp_dir"):
            for p in base.glob("**/*"):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    self.local_images.setdefault(p.name, p)

        self._vlm_timestamps: deque = deque()

    # ────────────────────── Milvus 数据 ──────────────────────

    def load_affected_rows(self):
        rows = self.milvus.query(collection_name=self.collection,
                                 filter="chunk_id >= 0", output_fields=["*"], limit=16384)
        affected = [r for r in rows if "暂无图片描述" in (r.get("content") or "")]
        print(f"[Milvus] {self.collection} 总行数={len(rows)}, 受影响行数={len(affected)}")
        return affected

    def collect_urls(self, rows):
        urls = []
        for r in rows:
            for u in PLACEHOLDER_RE.findall(r.get("content", "")):
                if u not in urls:
                    urls.append(u)
        print(f"[占位符] 唯一图片 URL 共 {len(urls)} 个")
        return urls

    # ────────────────────── VLM 补描述 ──────────────────────

    def _rate_limit(self, max_requests: int, window: int = 60):
        """与 _VLMSummarizer._enforce_rate_limit 相同的滑动窗口限速"""
        now = time.time()
        while self._vlm_timestamps and now - self._vlm_timestamps[0] >= window:
            self._vlm_timestamps.popleft()
        if len(self._vlm_timestamps) >= max_requests:
            sleep_dur = window - (now - self._vlm_timestamps[0])
            if sleep_dur > 0:
                print(f"  [限速] 暂停 {sleep_dur:.1f}s")
                time.sleep(sleep_dur)
        self._vlm_timestamps.append(time.time())

    def _find_local_image(self, url: str):
        return self.local_images.get(Path(url.rstrip('/')).name)

    def _read_context(self, content: str, url: str, span: int = 300) -> str:
        m = PLACEHOLDER_RE.search(content)
        if not m:
            return "暂无上下文"
        head = content[max(0, m.start() - span):m.start()]
        tail = content[m.end():m.end() + span]
        return f"{head}\n{tail}".strip() or "暂无上下文"

    def generate_descriptions(self, sources: dict):
        """sources: {url: (document_name, content)} —— VLM 上下文的来源"""
        todo = list(sources.keys())
        if self.limit is not None:
            todo = todo[:self.limit]

        rpm = getattr(self.config, "requests_per_minute", None) or 30
        for i, url in enumerate(todo, 1):
            img_path = self._find_local_image(url)
            if not img_path:
                self.failed_urls[url] = "本地未找到图片文件"
                print(f"  [{i}/{len(todo)}] [失败] 本地无此图: {Path(url.rstrip('/')).name}")
                continue
            try:
                with open(img_path, "rb") as f:
                    img_b64 = base64.b64encode(f.read()).decode("utf-8")
            except IOError as e:
                self.failed_urls[url] = f"读取失败: {e}"
                continue

            document_name, content = sources[url]
            context = self._read_context(content, url)

            self._rate_limit(rpm)
            try:
                resp = self.vlm_client.chat.completions.create(
                    model=self.config.vl_model,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": build_desc_prompt(document_name, context)},
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                        ],
                    }],
                    max_tokens=1024,
                    extra_body={"enable_thinking": False},
                )
                desc = strip_think(resp.choices[0].message.content or "")
                desc = desc.replace("\n", " ").strip()  # alt 文本内不允许换行
                if not desc:
                    raise ValueError("VLM 返回空描述")
                self.desc_by_url[url] = desc
                print(f"  [{i}/{len(todo)}] [{img_path.parent.parent.parent.name[:12]}] "
                      f"{Path(url.rstrip('/')).name[:16]}... -> {desc[:40]}")
            except Exception as e:
                self.failed_urls[url] = f"{type(e).__name__}: {str(e)[:120]}"
                print(f"  [{i}/{len(todo)}] [失败] {url[:60]}: {str(e)[:80]}")
            time.sleep(2)  # 轻微节流，避免瞬时并发

        print(f"\n[描述] 成功 {len(self.desc_by_url)} / 失败 {len(self.failed_urls)}")
        return self.desc_by_url

    # ────────────────────── Milvus 更新 ──────────────────────

    @staticmethod
    def replace_placeholders(content: str, desc_by_url: dict) -> str:
        # 按图片文件名匹配：同一张图在不同来源里 host 可能是 <IP>/MINIO_HOST/MINIO_HOST
        desc_by_name = {Path(u.rstrip('/')).name: d for u, d in desc_by_url.items()}
        def _sub(m):
            desc = desc_by_name.get(Path(m.group(1).rstrip('/')).name)
            return f"![{desc}]({m.group(1)})" if desc else m.group(0)
        return PLACEHOLDER_RE.sub(_sub, content)

    def embed_chunks(self, chunks):
        """按 EmbeddingChunksNode._embed_chunks 的方式重新生成向量"""
        from knowledge.utils.client.ai_clients import AIClients
        embed_model = AIClients.get_bge_m3_client()

        docs = [f"{c.get('item_name', '')}\n{c.get('content', '')}" for c in chunks]
        vec = embed_model.encode_documents(docs)
        sparse_csr = vec["sparse"]
        out = []
        for i, chunk in enumerate(chunks):
            chunk = dict(chunk)  # 不改入参
            chunk.pop("chunk_id", None)  # 新行由 Milvus auto_id 重新分配
            chunk["dense_vector"] = vec["dense"][i].tolist()
            s, e = sparse_csr.indptr[i], sparse_csr.indptr[i + 1]
            chunk["sparse_vector"] = dict(zip(sparse_csr.indices[s:e].tolist(),
                                              sparse_csr.data[s:e].tolist()))
            out.append(chunk)
        return out

    def update_milvus(self, rows):
        updatable = [r for r in rows
                     if any(u in self.desc_by_url for u in PLACEHOLDER_RE.findall(r.get("content", "")))]
        skipped = [r for r in rows if r not in updatable]
        print(f"\n[Milvus] 可更新行={len(updatable)}, 跳过行(含失败URL)={len(skipped)}")

        if not updatable:
            print("[Milvus] 无可更新数据")
            return

        # 1) 备份旧行（含向量，可人工回滚）
        backup_dir = KNOWLEDGE_ROOT / "tools"
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup_path = backup_dir / f"backfill_backup_{ts}.json"
        backup_path.write_text(json.dumps(updatable, ensure_ascii=False, indent=1),
                               encoding="utf-8")
        print(f"[备份] 旧行快照 -> {backup_path.name}")

        # 2) 构造新行 + 重嵌入
        new_rows = []
        for r in updatable:
            r2 = dict(r)
            r2["content"] = self.replace_placeholders(r["content"], self.desc_by_url)
            new_rows.append(r2)
        print(f"[嵌入] BGE-M3 重新编码 {len(new_rows)} 行...")
        new_rows = self.embed_chunks(new_rows)

        if not self.execute:
            print("[dry-run] 预览第一条更新（未写入 Milvus）：")
            old, new = updatable[0], new_rows[0]
            for m_old, m_new in zip(PLACEHOLDER_RE.finditer(old["content"]),
                                    PLACEHOLDER_RE.finditer(new["content"])):
                print(f"  旧: {m_old.group(0)[:80]}")
                print(f"  新: ![{self.desc_by_url[m_new.group(1)]}]({m_new.group(1)[:80]})")
            return

        # 3) delete 旧行 + insert 新行
        ids = [r["chunk_id"] for r in updatable]
        res = self.milvus.delete(collection_name=self.collection,
                                 filter=f"chunk_id in {ids}")
        print(f"[Milvus] 已删除 {len(ids)} 行旧数据: {str(res)[:80]}")
        ins = self.milvus.insert(collection_name=self.collection, data=new_rows)
        print(f"[Milvus] 已插入 {len(new_rows)} 行新数据: {str(ins)[:80]}")

    # ────────────────────── 本地文件回写 ──────────────────────

    def update_local_files(self):
        if not self.desc_by_url:
            return
        targets = []
        for base in (KNOWLEDGE_ROOT / "temp_data",
                     KNOWLEDGE_ROOT / "processor" / "import_processor" / "temp_dir"):
            for pat in ("**/chunks.json", "**/chunks_vector_bak.json",
                        "**/chunks_vector_ids.json", "**/*_new.md"):
                targets.extend(base.glob(pat))

        changed = 0
        for f in targets:
            try:
                text = f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            if "暂无图片描述" not in text:
                continue
            if f.suffix == ".json" and "chunks" in f.name:
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    continue
                chunks = data if isinstance(data, list) else data.get("chunks", [])
                hit = False
                for c in chunks:
                    if isinstance(c, dict) and "暂无图片描述" in (c.get("content") or ""):
                        new_c = self.replace_placeholders(c["content"], self.desc_by_url)
                        if new_c != c["content"]:
                            c["content"] = new_c
                            hit = True
                if not hit:
                    continue
                new_text = json.dumps(data, ensure_ascii=False, indent=4)
            else:  # markdown
                new_text = self.replace_placeholders(text, self.desc_by_url)
                if new_text == text:
                    continue
            bak = f.with_suffix(f.suffix + ".bak")
            if not bak.exists():
                bak.write_text(text, encoding="utf-8")
            f.write_text(new_text, encoding="utf-8")
            changed += 1
            print(f"[本地] 已回写 {f.relative_to(KNOWLEDGE_ROOT)} (备份: {bak.name})")
        print(f"[本地] 共回写 {changed} 个文件")

    def milvus_sources(self, rows) -> dict:
        """{url: (document_name, content)}，上下文来自 Milvus 行"""
        sources = {}
        for r in rows:
            for u in PLACEHOLDER_RE.findall(r.get("content", "")):
                sources.setdefault(u, (r.get("file_title", "") or "未知文档", r.get("content", "")))
        return sources

    def local_sources(self) -> dict:
        """{url: (document_name, content)}，上下文来自本地过程文件（--local-only 模式）"""
        sources = {}
        for base in (KNOWLEDGE_ROOT / "temp_data",
                     KNOWLEDGE_ROOT / "processor" / "import_processor" / "temp_dir"):
            for pat in ("**/chunks.json", "**/chunks_vector_bak.json", "**/chunks_vector_ids.json"):
                for f in base.glob(pat):
                    try:
                        data = json.loads(f.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                        continue
                    chunks = data if isinstance(data, list) else data.get("chunks", [])
                    for c in chunks:
                        if not (isinstance(c, dict) and "暂无图片描述" in (c.get("content") or "")):
                            continue
                        for u in PLACEHOLDER_RE.findall(c.get("content", "")):
                            sources.setdefault(u, (c.get("file_title", "") or "未知文档", c.get("content", "")))
        return sources

    # ────────────────────── 主流程 ──────────────────────

    def run(self):
        mode = "EXECUTE" if self.execute else "DRY-RUN"
        extra = " LOCAL-ONLY" if self.local_only else ""
        print(f"=== 图片描述补全 ({mode}{extra}) vl_model={self.config.vl_model} ===\n")

        if self.local_only:
            self.generate_descriptions(self.local_sources())
        else:
            rows = self.load_affected_rows()
            self.generate_descriptions(self.milvus_sources(rows))
            if self.failed_urls:
                print("\n[失败清单]")
                for u, reason in self.failed_urls.items():
                    print(f"  {u[:80]} -> {reason}")
            self.update_milvus(rows)

        if self.execute:
            self.update_local_files()

        print(f"\n=== 完成：成功 {len(self.desc_by_url)} 张, 失败 {len(self.failed_urls)} 张 ===")


def main():
    ap = argparse.ArgumentParser(description="补全历史入库的图片描述占位符")
    ap.add_argument("--execute", action="store_true", help="真正写入 Milvus 与本地文件（默认 dry-run）")
    ap.add_argument("--limit", type=int, default=None, help="最多处理 N 张图（小样本验证）")
    ap.add_argument("--local-only", action="store_true",
                    help="只处理本地过程文件（temp_data/temp_dir），不连 Milvus")
    args = ap.parse_args()

    Backfiller(execute=args.execute, limit=args.limit, local_only=args.local_only).run()


if __name__ == "__main__":
    main()
