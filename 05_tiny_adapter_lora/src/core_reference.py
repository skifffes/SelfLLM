def adapt(w, a, b, alpha):
    return w + (alpha / a.shape[0]) * (b @ a)
