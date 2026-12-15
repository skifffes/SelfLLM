import sqlite3
from contextlib import closing
from atlas import dump


def run(core, cfg, out, env, deadline):
    path = out / "synthetic.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS events (
            fact INTEGER, version INTEGER, value TEXT, expires INTEGER,
            source TEXT, PRIMARY KEY(fact,version))""")
        for i in range(cfg["sessions"]):
            events = [(1, "old", None, "session1")]
            if i % 4:
                events.append((2, "new", 5, "session2"))
            if i % 4 == 3:
                events.append((3, None, None, "withdraw"))
            for v, value, expires, source in reversed(events):
                db.execute("INSERT OR REPLACE INTO events VALUES(?,?,?,?,?)",
                           (i, v, value, expires, source))
    trace = []
    with closing(sqlite3.connect(path)) as db:
        for i in range(cfg["sessions"]):
            now = 6 if i % 4 == 2 else 4
            expected = ["old", "new", None, None][i % 4]
            history = db.execute("SELECT fact,version,value,expires FROM events").fetchall()
            full = [row[1:] for row in history if row[0] == i]
            latest = db.execute("""SELECT version,value,expires FROM events
                                 WHERE fact=? ORDER BY version DESC LIMIT 1""", (i,)).fetchall()
            pred = dict(no_memory=None, history=core.current(full, now), memory=core.current(latest, now))
            trace.append(dict(fact=i, now=now, events=full, expected=expected, predictions=pred,
                              rows_read=dict(no_memory=0, history=len(history), memory=len(latest))))
    dump(out / "trace.json", trace)
    return {name: dict(correct=sum(t["predictions"][name] == t["expected"] for t in trace),
                       rows_read=sum(t["rows_read"][name] for t in trace), sessions=len(trace))
            for name in ("no_memory", "history", "memory")}
