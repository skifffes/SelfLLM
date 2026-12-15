def select(rows, budget):
    eligible = [r for r in rows if r["violations"] == 0 and r["cost"] <= budget]
    winner = min(eligible, key=lambda r: (-r["correct"], r["cost"], r["id"]), default=None)
    return winner["id"] if winner else None
