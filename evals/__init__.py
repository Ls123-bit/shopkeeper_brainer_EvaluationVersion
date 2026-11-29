"""掌柜智库 RAG 评测套件（基于 Ragas）。

分层评测设计（降 LLM 调用成本的核心思路）：
- 检索层：gold-chunk 命中率 / Recall@5 / MRR，纯程序计算，零 LLM 成本；
- 生成层：Ragas 四件套（faithfulness / answer relevancy /
  context precision / context recall），LLM-as-judge，双轨可插拔
  （默认 qwen-flash，EVAL_LLM_PROVIDER=local 切 Ollama 本地模型）。
"""
