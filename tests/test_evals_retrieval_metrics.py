"""evals.retrieval_metrics 单测（纯程序指标，零外部依赖）。"""
from evals.retrieval_metrics import compute_retrieval_metrics, is_refusal_answer


def test_full_hit_at_rank1():
    m = compute_retrieval_metrics(
        ["测量直流电压时，将黑色表笔插入负极COM端口，红色表笔插入正极V端口。", "其他chunk"],
        ["黑色表笔插入负极COM端口"],
        k=5,
    )
    assert m["hit_rate"] == 1.0
    assert m["recall_at_k"] == 1.0
    assert m["mrr"] == 1.0


def test_miss_all_zero():
    m = compute_retrieval_metrics(["无关内容一", "无关内容二"], ["金标准片段"], k=5)
    assert m["hit_rate"] == 0.0
    assert m["recall_at_k"] == 0.0
    assert m["mrr"] == 0.0


def test_hit_at_rank3_mrr():
    m = compute_retrieval_metrics(
        ["chunk1", "chunk2", "HOLD键保持读数的说明在这里", "chunk4"],
        ["HOLD键保持读数"],
        k=5,
    )
    assert m["hit_rate"] == 1.0
    assert m["mrr"] == 1 / 3


def test_partial_recall_multiple_gold():
    m = compute_retrieval_metrics(
        ["含gold-A的chunk", "无关", "含gold-B的chunk"],
        ["gold-A", "gold-B", "gold-C"],
        k=5,
    )
    assert m["hit_rate"] == 1.0
    assert abs(m["recall_at_k"] - 2 / 3) < 1e-9
    assert m["mrr"] == 1.0


def test_case_and_whitespace_insensitive():
    m = compute_retrieval_metrics(["本机支持 USB-C 接口供电"], ["  usb-c  "], k=3)
    assert m["hit_rate"] == 1.0


def test_k_truncation():
    retrieved = [f"chunk{i}" for i in range(6)] + ["真正命中的gold片段"]
    m = compute_retrieval_metrics(retrieved, ["gold片段"], k=5)
    assert m["hit_rate"] == 0.0  # 命中在第 7 位，超出 top-5


def test_no_gold_returns_none():
    m = compute_retrieval_metrics(["任意chunk"], [], k=5)
    assert m["hit_rate"] is None
    assert m["recall_at_k"] is None
    assert m["recall_at_5"] is None
    assert m["recall_at_all"] is None
    assert m["mrr"] is None
    assert m["k"] == 5


def test_default_k_aligns_with_actual_reranked_length():
    """默认 k=None 对齐 reranked_docs 实际返回长度，同时报告 recall_at_5 与 recall_at_all。"""
    retrieved = [f"chunk{i}" for i in range(6)] + ["真正命中的gold片段"]
    m = compute_retrieval_metrics(retrieved, ["gold片段"])
    assert m["k"] == 7
    assert m["n_retrieved"] == 7
    assert m["hit_rate"] == 1.0
    assert m["recall_at_k"] == 1.0
    assert m["recall_at_all"] == 1.0
    assert m["recall_at_5"] == 0.0
    assert abs(m["mrr"] - 1 / 7) < 1e-9


def test_is_refusal_answer():
    assert is_refusal_answer("根据提供的参考内容，未提及 RS PRO RS-12 的防水等级信息。") is True
    assert is_refusal_answer("抱歉，我无法识别您询问的具体产品名称。") is True
    assert is_refusal_answer("   ") is True
    assert is_refusal_answer("将黑色表笔插入负极COM端口，红色表笔插入正极V端口。") is False
