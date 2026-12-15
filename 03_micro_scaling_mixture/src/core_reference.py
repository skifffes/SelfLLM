def mixture(batch, ratio):
    if batch < 1 or not 0 <= ratio <= 1:
        raise ValueError("invalid batch or ratio")
    a = int(batch * ratio + 0.5)
    return a, batch - a
