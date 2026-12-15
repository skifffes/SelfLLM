"""Select 20 examples per class from the unmodified TF Flowers archive."""
import argparse
import hashlib
from pathlib import Path
import random
import tarfile

from atlas import directory, dump

SHA256 = "4c54ace7911aaffe13a365c34f650e71dd5bf1be0a58b464e5a7183e3e595d9c"
LABELS = dict(daisy="daisy", dandelion="dandelion", roses="rose", sunflowers="sunflower", tulips="tulip")


def prepare(archive):
    root = directory(11) / "data"
    if (root/"image.json").exists():
        raise FileExistsError("An image manifest already exists")
    h = hashlib.sha256()
    with archive.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    if h.hexdigest() != SHA256:
        raise ValueError("Unexpected TF Flowers archive")
    rng = random.Random(1337)
    with tarfile.open(archive) as t:
        lines = t.extractfile("flower_photos/LICENSE.txt").read().decode("utf8").splitlines()
        credits = dict(line.split(" CC-BY by ", 1) for line in lines if " CC-BY by " in line)
        records = []
        for folder, label in LABELS.items():
            names = sorted(k for k in credits if k.startswith(folder+"/") and k.endswith(".jpg"))
            for key in rng.sample(names, 20):
                author, link = credits[key].rsplit(" - ", 1)
                records.append(dict(file="flowers/"+key, label=label, author=author, source=link,
                                    license="https://creativecommons.org/licenses/by/2.0/"))
        rng.shuffle(records)
        wanted = {"flower_photos/" + r["file"][8:]: r for r in records}
        assert len(wanted) == 100
        for item in t:
            if item.name in wanted and item.isfile():
                path = root / wanted.pop(item.name)["file"]
                assert path.resolve().is_relative_to(root.resolve())
                path.parent.mkdir(parents=True, exist_ok=True)
                data = t.extractfile(item).read()
                if path.exists() and path.read_bytes() != data:
                    raise FileExistsError(path)
                path.write_bytes(data)
        assert not wanted
    dump(root/"image.json", records)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    print("Images prepared", len(prepare(parser.parse_args().archive)))
