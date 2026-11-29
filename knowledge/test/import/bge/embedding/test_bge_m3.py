from pymilvus.model.hybrid import BGEM3EmbeddingFunction

# bge3-m3嵌入模型默认输出的稠密向量维度是1024  稀疏向量没有维度这个概念
bge_m3_ef = BGEM3EmbeddingFunction(
    model_name=r'<MODEL_DIR>\bge-m3',#一旦把BGE-M3下载到本地 模型的名字就写本地的路径地址
    device='cuda:0',  # Specify the device to use, e.g., 'cpu' or 'cuda:0'使用GPU
    use_fp16=True  # Specify whether to use fp16. Set to `False` if `device` is `cpu`.  # 半精度true 快一点(但一定要是GPU支持的)         单精度  false 慢一点
)

# 嵌入对象（query查询的问题 or document内容文档）encode_queries  # 用户问题嵌入（批量文档） or encode_documents() # 文档内容嵌入（一个文档）

vector_result = bge_m3_ef.encode_queries(queries=['我是中国人','你是美国人'])

# 1. 稠密向量
print(vector_result.get('dense')[0].tolist())  #只有一个问题 所以说拿到其中的[0]即为答案
# 2. 稀疏向量(token_id: 权重)--->字典{"token_id":"权重","token_id":"权重"，"token_id":权重}---》Milvus用户稀疏向量的结构必须是一个字典且key:必须是token_id value：必须是权重
sparse_array=vector_result.get('sparse')#稀疏向量重要的是 tokenid和每一个token所对应的权重
print(sparse_array)  #系数向量的结果是压缩矩阵（非零的) 剩下的全是零 占用大量的空间     2 条文本，词表总维度 250002 两条文本一共只有 7 个非零元素，其余二十多万维全部为 0，不需要存储。

