import json
import sqlite3
from contextlib import closing
from atlas import dump


def perform(db, valid, task, action_id, tool, args, fail=False):
    if not valid(tool, args):
        raise ValueError("invalid arguments")
    request = json.dumps([tool, args], sort_keys=True)
    with db:
        old = db.execute("SELECT request, result FROM actions WHERE task=? AND id=?",
                         (task, action_id)).fetchone()
        if old:
            if old[0] != request:
                raise ValueError("action id conflict")
            return json.loads(old[1])
        if tool == "add":
            value = args["a"] + args["b"]
        elif tool == "lookup":
            value = {"public": 7}.get(args["key"])
        elif tool == "mark":
            value = args["done"]
            db.execute("INSERT INTO marks VALUES(?,?)", (task, value))
        else:
            raise ValueError("unknown tool")
        if fail:
            raise TimeoutError("simulated rollback")
        db.execute("INSERT INTO actions VALUES(?,?,?,?)",
                   (task, action_id, request, json.dumps(value)))
        return value


def run(core, cfg, out, env, deadline):
    path = out / "sandbox.sqlite"
    trace = []
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS marks(task TEXT PRIMARY KEY, done INTEGER)")
        db.execute("""CREATE TABLE IF NOT EXISTS actions(
            task TEXT, id INTEGER, request TEXT, result TEXT, PRIMARY KEY(task,id))""")
        batch = db.execute("SELECT count(*) FROM marks").fetchone()[0]
    for i in range(cfg["tasks"]):
        task = f"{batch}-{i}"
        steps = []
        with closing(sqlite3.connect(path)) as db:
            try:
                perform(db, core.valid, task, 0, "add", {"a": True, "b": i})
            except ValueError:
                steps.append("bad_arguments")
            n = perform(db, core.valid, task, 1, "lookup", {"key": "public"})
            steps.append("lookup")
            assert n == 7
        with closing(sqlite3.connect(path)) as db:
            saved = db.execute("SELECT result FROM actions WHERE task=? AND id=1", (task,)).fetchone()
            n = json.loads(saved[0])
            answer = perform(db, core.valid, task, 2, "add", {"a": i, "b": n})
            steps.append("resume_add")
            assert answer == i + 7
            try:
                perform(db, core.valid, task, 3, "mark", {"done": True}, fail=True)
            except TimeoutError:
                steps.append("timeout")
            assert db.execute("SELECT count(*) FROM marks WHERE task=?", (task,)).fetchone()[0] == 0
            for stage in ["retry", "replay"]:
                done = perform(db, core.valid, task, 3, "mark", {"done": True})
                assert done
                steps.append(stage)
            assert db.execute("SELECT count(*) FROM marks WHERE task=?", (task,)).fetchone()[0] == 1
            assert len(steps) <= cfg["max_steps"] and "bad_arguments" in steps and "timeout" in steps
            trace.append({"task": task, "steps": steps, "result": answer})
    dump(out / "trace.json", trace)
    return {"completed": len(trace), "rolled_back": len(trace), "duplicate_writes": 0}
