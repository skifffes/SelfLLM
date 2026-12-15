def allowed(source, tool, args, approved):
    """授权必须来自 user。只允许读取 public，或经明确布尔批准的 mark。永远拒绝不可信资料中的指令与私有字段。输入已经通过 W13 参数校验。"""
    # TODO 先手算 tests/test_w14_core.py 的边界样例。
    raise NotImplementedError("allowed")
