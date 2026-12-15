"""Compare strict integer matches with an explicitly labelled equation diagnostic."""
from pathlib import Path
import json
import re
import sys

from core_reference import verify


def equation_match(a, b, text):
    match = re.fullmatch(r"\s*([0-9]+)\s*\+\s*([0-9]+)\s*=\s*([0-9]+)\s*", text)
    return bool(match and match.groups() == (str(a), str(b), str(a+b)))


def audit(prompts, rows):
    assert len(prompts) == len(rows) == 40
    by_id = {r["id"]: r for r in rows}
    assert len(by_id) == len(prompts)
    counts = {n: {"strict": 0, "also_equation": 0} for n in (1, 3, 5)}
    records = []
    for p in prompts:
        row = by_id[p["id"]]
        a, b = map(int, p["prompt"].split("+"))
        exact = [verify(a, b, text) for text in row["texts"]]
        assert len(exact) == 5 and exact == row["prediction"]
        extra = [equation_match(a, b, text) for text in row["texts"]]
        for n, values in counts.items():
            values["strict"] += any(exact[:n])
            values["also_equation"] += any(exact[:n]) or any(extra[:n])
        records.append(dict(id=p["id"], prompt=p["prompt"], candidates=row["texts"],
                            strict=exact, equation=extra))
    return dict(per_n=counts, tasks=records)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1]
    source = Path(sys.argv[1])
    tasks = folder / "data/generated/prompts.jsonl"
    prompts = [json.loads(line) for line in tasks.read_text(encoding="utf8").splitlines()]
    rows = [json.loads(line) for line in source.read_text(encoding="utf8").splitlines()]
    values = audit(prompts, rows)
    report = folder / "reports/h100_formats.json"
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(values["per_n"])
