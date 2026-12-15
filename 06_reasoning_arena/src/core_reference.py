def vote(answers):
    counts = {}
    for item in answers:
        if item is not None:
            counts[item] = counts.get(item, 0) + 1
    return max(counts, key=counts.get, default=None)
