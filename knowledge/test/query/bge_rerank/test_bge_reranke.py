from FlagEmbedding import FlagReranker

reranker = FlagReranker(
    model_name_or_path=r"<MODEL_DIR>\\bge-reranker-large\\BAAI_bge-reranker-base",
    device="cuda",
    use_fp16=True
)

# 计算相关性得分
pairs = [
    ("什么是万用表？", "万用表是一种测量电压、电流、电阻的仪器"),
    ("什么是万用表？", "今天天气很好")
]

scores = reranker.compute_score(sentence_pairs=("什么是万用表？", "万用表是一种测量电压、电流、电阻的仪器"))  # [分数1,分数2]:只会计算q-d得分，排序交给业务层  不会对分数进行排序哈  sentence_pairs=pairs
print(scores)