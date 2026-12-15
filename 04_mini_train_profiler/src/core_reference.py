def microbatch(batch, accum):
    if batch <= 0 or accum <= 0 or batch % accum:
        raise ValueError("cannot partition batch")
    return batch // accum, 1 / accum
