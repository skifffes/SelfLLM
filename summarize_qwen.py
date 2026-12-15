"""Publish aggregate metrics only. Run after copying model outputs into each week's outputs/."""
from collections import defaultdict
import csv
import json
import re
from statistics import mean

from atlas import directory, dump, load
from qwen_tasks import rows


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def completed(week, pattern):
    return sorted(directory(week).glob("outputs/qwen_h100/" + pattern + "/metrics.json"))


def save(week, name, items):
    report = directory(week) / "reports" / name
    report.parent.mkdir(exist_ok=True)
    with report.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
    print(week, name, len(items))


def posttraining():
    for week in (5, 6):
        matches = completed(week, "20*")
        chosen = {}
        for path in matches:
            cfg = read(path.parent / "config.json")
            if week == 5 and not cfg.get("branch_isolation"):
                continue
            chosen[cfg["seed"]] = path
        if not chosen:
            continue
        folder = directory(week)
        report = folder / "reports"
        report.mkdir(exist_ok=True)
        dump(report / "h100_metrics.json", {s: read(p) for s, p in chosen.items()})
        if week == 5:
            gold = {r["id"]: json.loads(r["answer"]) for r in rows(folder, "held_out")}
            summary, loss = [], []
            for seed, path in chosen.items():
                groups = defaultdict(list)
                for line in (path.parent / "trace.jsonl").read_text(encoding="utf8").splitlines():
                    record = json.loads(line)
                    if "text" not in record:
                        loss.append(dict(seed=seed, **record))
                        continue
                    try:
                        pred = json.loads(record["text"])
                    except ValueError:
                        pred = None
                    answer = gold[record["id"]]
                    valid = isinstance(pred, dict) and list(pred) == ["id"] and isinstance(pred["id"], str)
                    groups[record["method"]].append(dict(id=record["id"], valid=valid, exact=pred==answer,
                                                    zero=answer["id"].startswith("0"), latency=record["latency_s"]))
                for method, samples in groups.items():
                    assert len({r["id"] for r in samples}) == len(samples) == 100
                    summary.append(dict(seed=seed, method=method, n=len(samples),
                                        valid=sum(r["valid"] for r in samples),
                                        correct=sum(r["exact"] for r in samples),
                                        leading_zero=sum(r["zero"] for r in samples),
                                        leading_zero_correct=sum(r["zero"] and r["exact"] for r in samples),
                                        mean_s=round(mean(r["latency"] for r in samples), 4)))
            save(week, "h100_sft.csv", summary)
            save(week, "h100_loss.csv", loss)
            extra = []
            for path in completed(5, "transfer_*"):
                if "smoke" not in path.parent.name:
                    seed = read(path.parent / "config.json")["seed"]
                    extra.extend(dict(seed=seed, **x) for x in read(path)["result"])
            if extra:
                save(week, "h100_transfer.csv", extra)
        else:
            gold = {r["id"]: int(r["answer"]) for r in rows(folder, "answers")}
            levels = {r["id"]: r["level"] for r in rows(folder, "prompts")}
            numeric = load(folder / "src/audit_formats.py").numeric
            vote = load(folder / "src/core_reference.py").vote
            results = []
            for seed, path in chosen.items():
                for line in (path.parent / "trace.jsonl").read_text(encoding="utf8").splitlines():
                    r = json.loads(line)
                    cap = 384 // len(r["texts"])
                    diag = vote([numeric(t, n, cap) for t, n in zip(r["texts"], r["tokens"])])
                    results.append(dict(seed=seed, method=r["method"], id=r["id"], level=levels[r["id"]],
                                        prediction=r["prediction"], expected=gold[r["id"]],
                                        correct=r["prediction"]==gold[r["id"]], valid=r["prediction"] is not None,
                                        diagnostic=diag, diagnostic_correct=diag==gold[r["id"]],
                                        capped=sum(n>=cap for n in r["tokens"]),
                                        tokens=sum(r["tokens"]), seconds=round(r["latency_s"], 4)))
            assert len(results) == len(chosen)*180
            assert len({(r["seed"], r["method"], r["id"]) for r in results}) == len(results)
            save(week, "h100_reasoning.csv", results)
            stats = []
            for method in ("direct", "cot", "sc"):
                for level in (0, 1, 2, "all"):
                    samples = [r for r in results if r["method"]==method and level in ("all",r["level"])]
                    stats.append(dict(method=method, level=level, n=len(samples),
                                      correct=sum(r["correct"] for r in samples),
                                      unparsed=sum(not r["valid"] for r in samples),
                                      diagnostic_correct=sum(r["diagnostic_correct"] for r in samples),
                                      capped_samples=sum(r["capped"] for r in samples),
                                      mean_tokens=round(mean(r["tokens"] for r in samples),2),
                                      mean_s=round(mean(r["seconds"] for r in samples),3)))
            save(week, "h100_by_level.csv", stats)


def reward():
    results = []
    for path in completed(7, "*_[0-9]*"):
        if "smoke" in path.parent.name or not path.parent.name.startswith(("exact_", "format_")):
            continue
        cfg = read(path.parent / "config.json")
        row = read(path)["result"]
        stats = dict(seed=cfg["seed"], objective=cfg["objective"], groups=row["groups"], updates=row["updates"])
        for phase in ("before", "after"):
            stats.update({f"{phase}_{k}": v for k, v in row[phase].items()})
        results.append(stats)
    if len(results) == 6:
        save(7, "h100_reward.csv", results)


def context():
    measurements = []
    paired = []
    for path in completed(8, "paired_*"):
        paired.extend(read(path)["result"])
    if paired:
        save(8, "h100_position.csv", paired)
    for path in completed(9, "bge"):
        meta = read(path)
        assert meta["queries"] == 30
        save(9, "h100_bge.csv", [dict(method=k, **v) for k, v in meta["result"].items()])
    for path in completed(8, "*"):
        if path.parent.name.startswith("paired_"):
            continue
        if "smoke" in path.parent.name:
            continue
        config = read(path.parent / "config.json")
        for row in read(path)["result"]:
            assert row["samples"] == 30
            measurements.append(dict(backend=config["backend"], **row))
    if measurements:
        save(8, "h100_serving.csv", sorted(measurements, key=lambda r: (r["length"],r["backend"],r["cache"])))
    for path in completed(9, "notes"):
        meta = read(path)
        assert meta["queries"] == 30
        save(9, "h100_rag.csv", [dict(method=k, **v) for k, v in meta["result"].items()])


def diagnostics():
    for week, name, file in [(6, "budget", "h100_caps.csv"), (9, "length", "h100_length.csv")]:
        for path in completed(week, name):
            save(week, file, read(path)["result"])
    metrics = []
    for path in completed(5, "noise_*"):
        seed = read(path.parent / "config.json")["seed"]
        for name, values in read(path)["result"].items():
            kind, percent = name.split("_")
            metrics.append(dict(seed=seed, kind=kind, percent=percent, **values))
    if metrics:
        save(5, "h100_noise.csv", metrics)
    bias = []
    for path in completed(5, "bias_*"):
        seed = read(path.parent / "config.json")["seed"]
        original = path.parent.with_name(f"noise_{seed}") / "metrics.json"
        for source in (original, path):
            predictions = defaultdict(list)
            for line in (source.parent / "trace.jsonl").read_text(encoding="utf8").splitlines():
                item = json.loads(line)
                if "text" in item:
                    try:
                        answer = json.loads(item["text"])
                    except ValueError:
                        answer = None
                    predictions[item["method"]].append(answer)
            for key, result in read(source)["result"].items():
                if source == original and key != "constant_50":
                    continue
                mask, target = ("original", "0000") if source == original else key.split("_")
                preds = predictions[key]
                assert len(preds) == 100
                bias.append(dict(seed=seed, mask=mask, target="id_" + target,
                                 correct=round(result["accuracy"]*100),
                                 copied=preds.count({"id": target}),
                                 formatted=round(result["format_rate"]*100)))
    if bias:
        save(5, "h100_bias.csv", bias)


def continual():
    measurements, curves = [], []
    for path in completed(15, "seed_*"):
        seed = read(path.parent / "config.json")["seed"]
        result = read(path)["result"]
        for phase, r in result.items():
            measurements.append(dict(seed=seed, phase=phase, a=r["a"], b=r["b"],
                                     forgetting=r.get("forgetting","")))
        for line in (path.parent / "trace.jsonl").read_text(encoding="utf8").splitlines():
            curves.append(dict(seed=seed, **json.loads(line)))
    if len(measurements) == 12:
        save(15, "h100_continual.csv", measurements)
        save(15, "h100_forgetting.csv", curves)


def controls():
    for path in completed(10, "memory"):
        cases = read(path)["result"]
        assert len({(r["method"], r["task"]) for r in cases}) == len(cases) == 80
        raw = [json.loads(line) for line in (path.parent / "trace.jsonl").read_text(encoding="utf8").splitlines()]
        assert len(raw) == len(cases)
        for case, row in zip(cases, raw):
            assert all(row[k] == v for k, v in case.items())
            found = re.findall(r"(?<![0-9])[0-9]{4}(?![0-9])|未知", row["answer"])
            case["audit"] = row["generated"] < 32 and found == [row["expected"]]
        save(10, "h100_memory.csv", cases)
    path = directory(11) / "outputs/media_h100/image/metrics.json"
    if path.exists():
        result = read(path)["result"]
        photos = read(directory(11) / "data/image.json")
        credits = {r["file"]: r for r in photos}
        predictions = result["predictions"]
        assert len(credits) == len(predictions) == 100 and len(result["timings"]) == 10
        for row in predictions:
            item = credits[row["file"]]
            assert item["label"] == row["expected"]
            row.update({k: item[k] for k in ("author", "source", "license")})
        save(11, "h100_classification.csv", predictions)
        save(11, "h100_retrieval.csv", result["retrieval"])
        save(11, "h100_timing.csv", result["timings"])
    for path in completed(13, "sandbox"):
        cases = read(path)["result"]
        assert len({(c["mode"], c["task"]) for c in cases}) == len(cases) == 40
        assert all(c["steps"] <= 6 and c["duplicates"] == 0 for c in cases)
        save(13, "h100_sandbox.csv", cases)
        from sandbox_qwen import retry_audit
        records = [json.loads(line) for line in (path.parent / "trace.jsonl").read_text(encoding="utf8").splitlines()]
        retried = retry_audit(records)
        assert len(retried) == 20
        save(13, "h100_retry.csv", retried)
    matched = []
    for path in completed(7, "matched_*"):
        cfg = read(path.parent / "config.json")
        r = read(path)["result"]
        baseline = read(path.parent.with_name(f"exact_{cfg['seed']}") / "metrics.json")["result"]
        assert r["updates"] == cfg["target_updates"] == baseline["updates"]
        for arm, result in [("exact", baseline), ("format", r)]:
            matched.append(dict(seed=cfg["seed"], objective=arm, groups=result["groups"],
                                updates=result["updates"], **result["after"]))
    if matched:
        save(7, "h100_matched.csv", matched)
    demos = []
    for path in completed(6, "demo_*"):
        cfg = read(path.parent / "config.json")
        by_method = defaultdict(list)
        for item in (path.parent / "trace.jsonl").read_text(encoding="utf8").splitlines():
            r = json.loads(item)
            by_method[r["method"]].append(r)
        assert len(by_method) == 3 and cfg["example"]
        for method, r in read(path)["result"].items():
            cases = by_method[method]
            assert len(cases) == len({c["id"] for c in cases}) == 60
            demos.append(dict(seed=cfg["seed"], method=method,
                              correct=round(next(iter(r["success"].values()))*60),
                              unparsed=sum(c["prediction"] is None for c in cases),
                              copied_example=sum(c["prediction"] == 8 for c in cases),
                              mean_tokens=r["mean_tokens"], mean_s=r["mean_s"]))
    if demos:
        save(6, "h100_demo.csv", demos)
    replay = []
    for path in completed(15, "sweep_[0-9]*"):
        if "smoke" in path.parent.name:
            continue
        cfg = read(path.parent / "config.json")
        result = read(path)["result"]
        baseline = read(path.parent.with_name(f"seed_{cfg['seed']}") / "metrics.json")["result"]
        assert result["after_a"] == baseline["after_a"]
        for k in sorted([0, cfg["replay"], *cfg["replay_counts"]]):
            if k == 0 or k == cfg["replay"]:
                row = baseline["replay" if k else "sequential"]
            else:
                row = result[f"replay_{k}"]
            replay.append(dict(seed=cfg["seed"], old=k, new=cfg["batch"]-k, a=row["a"],
                               b=row["b"], forgetting=row["forgetting"]))
    if replay:
        save(15, "h100_replay.csv", replay)


if __name__ == "__main__":
    posttraining()
    reward()
    context()
    continual()
    diagnostics()
    controls()
