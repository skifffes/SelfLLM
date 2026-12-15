"""Build deterministic W05-W07 synthetic inputs. Does not load models."""
import hashlib
import json
import random

from atlas import directory, dump


def write(folder, name, rows):
    path = folder / (name + ".jsonl")
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_bytes(body.encode())
    return {"rows": len(rows), "sha256": hashlib.sha256(body.encode()).hexdigest()}


def operands(seed, week, count):
    rng = random.Random(seed + week)
    for i in range(count):
        yield 100 + i, rng.randint(2, 24), rng.randint(2, 12)


def build(week):
    base = directory(week)
    config = json.loads((base / "config.json").read_text(encoding="utf8"))
    output = base / "data/generated"
    output.mkdir(parents=True, exist_ok=True)
    target = config["target"]
    rng = random.Random(config["seed"] + week)
    files = {}
    if week == 5:
        items = []
        numbers = rng.sample(range(10000), target["train"] + target["held_out"])
        for i, number in enumerate(numbers):
            code = f"{number:04}"
            prompt = f"将订单号 {code} 转为 JSON，只保留字符串字段 id，保留前导零。"
            items.append(dict(id=i, prompt=prompt, answer=json.dumps({"id": code})))
        rng.shuffle(items)
        train, test = items[:target["train"]], items[target["train"]:]
        noisy = [row.copy() for row in train]
        for i in rng.sample(range(len(noisy)), len(noisy) // 10):
            noisy[i]["answer"] = train[(i+1) % len(train)]["answer"]
        assert not ({r["prompt"] for r in train} & {r["prompt"] for r in test})
        files["train"] = write(output, "train", train)
        files["noisy"] = write(output, "noisy", noisy)
        files["held_out"] = write(output, "held_out", test)
    else:
        questions, answers = [], []
        count = target["questions"] if week == 6 else target["held_out"]
        for i, (a, b, c) in enumerate(operands(config["seed"], week, count)):
            level = i % 3 if week == 6 else 0
            expr, answer = [(f"{a}+{b}", a + b), (f"{a} - {b} * {c}", a - b*c),
                            (f"({a} + {b}) * {c} - {b}", (a+b)*c-b)][level]
            questions.append(dict(id=i, level=level, prompt=expr))
            answers.append(dict(id=i, answer=str(answer)))
        assert len({r["prompt"] for r in questions}) == count
        files["prompts"] = write(output, "prompts", questions)
        files["answers"] = write(output, "answers", answers)
    dump(output / "manifest.json", files)
    print(f"W{week:02}", {k: v["rows"] for k, v in files.items()})


if __name__ == "__main__":
    for n in [5, 6, 7]:
        build(n)
