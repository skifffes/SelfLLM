def replay(history, k, rng):
    if k < 0:
        raise ValueError("negative replay budget")
    return rng.sample(history, min(k, len(history)))
