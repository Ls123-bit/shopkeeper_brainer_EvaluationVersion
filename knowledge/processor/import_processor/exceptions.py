"""
导入流程自定义异常类

统一错误处理，提供更清晰的错误信息
"""


class ImportProcessError(Exception):  #class 类名（继承的类名）
    """导入流程基础异常"""


#实例的赋值  构造函数
    def __init__(self, message: str, node_name: str = "", cause: Exception = None):
        self.node_name = node_name
        self.cause = cause
        super().__init__(message)

    def __str__(self):
        parts = []
        if self.node_name:
            parts.append(f"[{self.node_name}]")
        parts.append(super().__str__())
        if self.cause:
            parts.append(f"(原因: {self.cause})")
        return " ".join(parts)



class StateFieldError(ImportProcessError):
    """状态字段错误。

    从 state 中获取必需字段缺失、为空或类型不符时抛出。

    Attributes:
        field_name: 缺失或无效的字段名称。
        expected_type: 期望的字段类型（可选）。
    """

    def __init__(
            self,
            node_name: str = "",
            field_name: str = "",
            expected_type: type = None,
            message: str = "",
            cause: Exception = None,
    ):
        self.field_name = field_name
        self.expected_type = expected_type
        if not message:
            message = f"状态字段 '{field_name}' 缺失或无效"
            if expected_type:
                message += f"，期望类型: {expected_type.__name__}"
        super().__init__(message, node_name=node_name, cause=cause)


class ConfigurationError(ImportProcessError):
    """配置错误：环境变量缺失或配置值无效"""
    pass


class FileProcessingError(ImportProcessError):
    """文件处理错误：文件不存在、格式错误、读写失败"""
    pass


class PdfConversionError(FileProcessingError):
    """PDF 转换错误：MinerU 转换失败"""
    pass


class ImageProcessingError(FileProcessingError):
    """图片处理错误：图片总结、上传失败"""
    pass


class DocumentSplitError(ImportProcessError):
    """文档切分错误：切分逻辑异常"""
    pass


class EmbeddingError(ImportProcessError):
    """向量化错误：模型调用失败、向量生成异常"""
    pass


class LLMError(ImportProcessError):
    """LLM 调用错误：API 调用失败、响应解析失败"""
    pass


class StorageError(ImportProcessError):
    """存储错误：数据库操作失败"""
    pass


class MilvusError(StorageError):
    """Milvus 存储错误"""
    pass


class MinioError(StorageError):
    """MinIO 存储错误"""
    pass


class ValidationError(ImportProcessError):
    """数据验证错误：输入数据不符合预期"""
    pass


class UnsupportedFormatError(ValidationError):
    """不支持的文件格式：后缀不在 DocumentParserFactory 注册表中

    Attributes:
        ext: 不支持的文件后缀（如 .doc）
        supported: 当前支持的后缀集合（用于拼装提示信息）
    """

    def __init__(self, ext: str = "", supported: "set[str] | None" = None,
                 message: str = "", node_name: str = "", cause: Exception = None):
        self.ext = ext
        self.supported = supported
        if not message:
            message = f"不支持的文件格式: {ext or '未知后缀'}"
            if supported:
                message += f"，当前支持: {', '.join(sorted(supported))}"
            if ext and ext in {".doc", ".xls", ".ppt"}:
                message += f"（旧版 {ext} 格式请先用 Office 另存为对应的新格式，如 .docx/.xlsx/.pptx）"
        super().__init__(message, node_name=node_name, cause=cause)


class DocumentParseError(FileProcessingError):
    """文档解析错误：DocumentParser 解析过程失败（损坏文件、引擎异常等）"""
    pass
