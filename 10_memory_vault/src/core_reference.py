def current(events, now):
    if not events:
        return None
    _, value, expires = max(events, key=lambda event: event[0])
    return value if expires is None or now < expires else None
