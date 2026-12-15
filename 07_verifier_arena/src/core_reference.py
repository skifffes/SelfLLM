def verify(a, b, candidate):
    return isinstance(candidate, str) and candidate.strip() == str(a + b)
