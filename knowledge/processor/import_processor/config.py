"""
导入流程配置管理模块

集中管理所有配置项，支持环境变量覆盖
"""

from dataclasses import dataclass, field
from typing import Set, Optional
import os
from dotenv import load_dotenv  #load_dotenv 专门负责把，env中的kv对放到环境变量里 所以可以让类在环境里面读便可以拿到

load_dotenv()


@dataclass
class ImportConfig:
    """导入流程配置"""

    # ==================== 文档处理配置 ====================
    max_content_length: int = 1000  # 切片最大长度
    img_content_length: int = 200  # 图片上下文最大长度
    min_content_length: int = 500  # 合并短内容的最小长度
    overlap_sentences: int = 1  # 句子级切分时的重叠句数
    item_name_chunk_k: int = 3  # 商品名识别时使用的切片数量
    item_name_chunk_size: int = 2500  # 商品名识别时使用的切片内容长度

    image_extensions: Set[str] = field(
        default_factory=lambda: {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
    )

    # ==================== 多格式解析 / OCR 配置 ====================
    excel_max_table_rows: int = field(
        default_factory=lambda: int(os.getenv("EXCEL_MAX_TABLE_ROWS", "50"))
    )
    ocr_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("OCR_CONFIDENCE_THRESHOLD", "0.6"))
    )
    ocr_preprocess: str = field(
        default_factory=lambda: os.getenv("OCR_PREPROCESS", "light")  # none/light/full
    )
    ocr_secondary_engine: str = field(
        default_factory=lambda: os.getenv("OCR_SECONDARY_ENGINE", "auto")  # auto/off
    )
    ocr_llm_correct: bool = field(
        default_factory=lambda: os.getenv("OCR_LLM_CORRECT", "false").lower() == "true"
    )
    mathpix_api_key: str = field(
        default_factory=lambda: os.getenv("MATHPIX_API_KEY", "")  # 空 = 公式模块禁用
    )

    # ==================== LLM 配置 ====================
    openai_api_base: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_BASE", "")
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    vl_model: str = field(
        default_factory=lambda: os.getenv("VL_MODEL", "")
    )
    item_model: str = field(
        default_factory=lambda: os.getenv("ITEM_MODEL", "")
    )
    default_model: str = field(
        default_factory=lambda: os.getenv("MODEL", "")
    )

    # ==================== Milvus 配置 ====================
    milvus_url: str = field(
        default_factory=lambda: os.getenv("MILVUS_URL", "")
    )
    chunks_collection: str = field(
        default_factory=lambda: os.getenv("CHUNKS_COLLECTION", "")
    )
    item_name_collection: str = field(
        default_factory=lambda: os.getenv("ITEM_NAME_COLLECTION", "")
    )
    entity_name_collection: str = field(
        default_factory=lambda: os.getenv("ENTITY_NAME_COLLECTION", "")
    )

    # ==================== MinIO 配置 ====================
    minio_endpoint: str = field(
        default_factory=lambda: os.getenv("MINIO_ENDPOINT", "")
    )
    minio_access_key: str = field(
        default_factory=lambda: os.getenv("MINIO_ACCESS_KEY", "")
    )
    minio_secret_key: str = field(
        default_factory=lambda: os.getenv("MINIO_SECRET_KEY", "")
    )
    minio_bucket: str = field(
        default_factory=lambda: os.getenv("MINIO_BUCKET_NAME", "")
    )
    minio_secure: bool = False

    # ==================== 向量配置 ====================
    embedding_dim: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "1024"))
    )
    embedding_batch_size: int = 8  # 修改 不固定的

    # ==================== 速率限制 ====================
    requests_per_minute: int = 15  # 图片总结 API 速率限制

    @classmethod
    def from_env(cls) -> "ImportConfig":
        """从环境变量加载配置"""
        return cls()   #相当于得到ImportConfig这个类的实例

    # http://<IP>:9000/
    def get_minio_base_url(self):
        base_protocol = "https://" if self.minio_secure else "http://"
        return base_protocol + f"{self.minio_endpoint}"


# ==================== 全局单例 ====================
_config: Optional[ImportConfig] = None


def get_config() -> ImportConfig:   #构造方法专门得到类的实例。只是用全局单例的方式做的    **单例（Singleton）：一个类，在整个程序生命周期，有且只能创建出唯一的一个实例对象。**
#**全局单例：把这个唯一实例，变成程序全局都可以访问到的对象，整个项目所有地方拿到的都是同一个对象。**
    """获取配置单例"""
    global _config
    if _config is None:
        _config = ImportConfig.from_env()  #如果找不到 就调用ImportConfig.from_env  第一次没有值 第二次在调用直接返回实例
    return _config
