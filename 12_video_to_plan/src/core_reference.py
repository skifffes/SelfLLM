def next_event(observed, goals):
    pos = 0
    for event in observed:
        if pos < len(goals) and event == goals[pos]:
            pos += 1
    return goals[pos] if pos < len(goals) else None
