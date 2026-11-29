"""Ragas 评测指标的中文 prompt 适配（M3）。

ragas 0.4.4 collections 指标的 prompt 结构：
    instruction（英文指令）+ few-shot examples（英文示例）+ output_model（JSON schema）。
适配策略（面试讲点）：**只翻 instruction，不动 examples 与 output_model**——
instructor 结构化输出的字段名（statements/verdict 等）必须保持英文，
few-shot 示例的格式示范作用不受语言影响；手写中文指令比 ragas 自带的
LLM `adapt()` 更稳、零额外成本、结果确定。
"""

ZH_INSTRUCTIONS = {
    # 忠实度第一步：回答 → 原子陈述句
    'faithfulness_statement': (
        '给定一个问题和一段回答，请把回答中的每个句子拆解成一个或多个语义完整、'
        '可独立理解的陈述句。注意：陈述句中不得使用任何代词（如"它/他/该产品/这款设备"），'
        '必须还原为具体的指代对象。'
    ),
    # 忠实度第二步：陈述句逐条 NLI 判定
    'faithfulness_nli': (
        '你的任务是根据给定的上下文判断一组陈述句的忠实度。对每条陈述句输出 verdict：'
        '如果该陈述句能从上下文中直接推断出来，输出 1；不能直接推断出来，输出 0。'
    ),
    # 答案相关性：反向生成问题 + 非实质性判定
    'answer_relevancy': (
        '请根据给定的回答反向生成一个用户可能会问的问题，并判断该回答是否属于"非实质性回答"。'
        '如果回答含糊其辞、答非所问或没有实际内容（例如"我不知道""不确定""视情况而定"），'
        'noncommittal 输出 1；如果回答有实质内容，noncommittal 输出 0。'
    ),
    # 上下文精确率：逐条上下文对得出答案的帮助判定
    'context_precision': (
        '给定问题、回答和上下文，请判断该上下文对得出给定回答是否有帮助。'
        '有帮助输出 verdict "1"，没有帮助输出 "0"，以 JSON 输出。'
    ),
    # 上下文召回率：回答的陈述句逐条归因判定
    'context_recall': (
        '给定上下文和一段回答，请逐条分析回答中的每个陈述句，'
        '判断该陈述句是否能归因于（被上下文支持）给定的上下文。'
        '二值判定：能归因输出 1，不能归因输出 0，并给出简要理由。'
    ),
}

# (指标名, prompt 属性名, 中文指令 key)
_PROMPT_MAP = [
    ('faithfulness', 'statement_generator_prompt', 'faithfulness_statement'),
    ('faithfulness', 'nli_statement_prompt', 'faithfulness_nli'),
    ('answer_relevancy', 'prompt', 'answer_relevancy'),
    ('context_precision', 'prompt', 'context_precision'),
    ('context_recall', 'prompt', 'context_recall'),
]


def apply_chinese_prompts(metrics: dict) -> None:
    """原地覆盖四件套指标的 instruction 为中文（examples 与 output_model 不动）。"""
    for metric_name, prompt_attr, zh_key in _PROMPT_MAP:
        prompt = getattr(metrics[metric_name], prompt_attr)
        prompt.instruction = ZH_INSTRUCTIONS[zh_key]
        prompt.language = 'mandarin'  # 元数据一致性；输出 schema 仍是英文
