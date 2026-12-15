def current(events, now):
    """输入若干 (version, value, expires) 和时间 now，取最高版本的值。值为 None 表示撤回，expires 为 None 表示长期有效。到期或无记录返回 None，不能回退到旧版本。"""
    # TODO 先手算 tests/test_w10_core.py 的边界样例。
    raise NotImplementedError("current")
