import math

def match(query, candidates):
    def score(v):
        norm = math.hypot(*v) * math.hypot(*query)
        if not norm or len(query) != len(v):
            raise ValueError("invalid embedding")
        return sum(x * y for x, y in zip(query, v)) / norm

    return max(range(len(candidates)), key=lambda i: score(candidates[i]))
