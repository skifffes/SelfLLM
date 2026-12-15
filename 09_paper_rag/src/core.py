import math

def retrieve(query, docs, k):
    """按 BM25 给分词后的文档列表排序，返回前 k 个下标。使用 log(1+(N-df+0.5)/(df+0.5))，k1=1.5、b=0.75。同分保留原顺序，不返回零分文档。"""
    # TODO 先手算 tests/test_w09_core.py 的边界样例。
    raise NotImplementedError("retrieve")
