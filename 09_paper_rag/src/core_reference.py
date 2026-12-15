import math

def retrieve(query, docs, k):
    if not docs or k <= 0:
        return []
    avg = sum(map(len, docs)) / len(docs) or 1
    scores = [0.0] * len(docs)
    for term in sorted(set(query)):
        df = sum(term in d for d in docs)
        idf = math.log1p((len(docs) - df + .5) / (df + .5))
        for i, doc in enumerate(docs):
            tf = doc.count(term)
            scores[i] += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * len(doc) / avg))
    return [i for i in sorted(range(len(docs)), key=lambda j: -scores[j]) if scores[i] > 0][:k]
