import math

def percentile(samples, p):
    if not samples or not 0 < p <= 1:
        raise ValueError("invalid percentile")
    return sorted(samples)[math.ceil(len(samples) * p) - 1]
