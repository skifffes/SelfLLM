"""Local-only W11/W12 evaluation. Reads explicitly listed, licensed files under data/."""
import argparse
import json
from pathlib import Path
import time
import unicodedata
import wave

from atlas import directory, dump, load


def read_records(kind, count):
    root = (directory(12 if kind == "video" else 11) / "data").resolve()
    records = json.loads((root / f"{kind}.json").read_text(encoding="utf8"))
    files = set()
    for row in records:
        file = (root / row["file"]).resolve()
        if not row["license"].strip() or not file.is_relative_to(root) or not file.is_file():
            raise ValueError("Missing license or invalid data path")
        if file in files:
            raise ValueError("Repeated input")
        files.add(file)
        row["path"] = file
    if len(files) != count:
        raise ValueError(f"Expected {count} distinct {kind} inputs")
    return records


def normalize(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def edits(a, b):
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
        prev = row
    return prev[-1]


def indices(total, fps, rate, count):
    if rate:
        return [round(i * fps / rate) for i in range(int(total * rate / fps))]
    return [round(i * (total-1)/(count-1)) for i in range(count)]


def clip_backend(path):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval().cuda()
    processor = CLIPProcessor.from_pretrained(path, local_files_only=True)
    if model.config.vision_config.patch_size != 32 or model.config.projection_dim != 512:
        raise ValueError("Expected CLIP ViT-B/32")

    @torch.inference_mode()
    def classify(images, labels):
        x = processor(text=labels, images=images, padding=True, return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        scores = model(**x).logits_per_image
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-start)*1000
        return scores.tolist(), elapsed, torch.cuda.max_memory_allocated()/2**20
    return classify


def images(classify, records):
    from PIL import Image
    labels = sorted({r["label"] for r in records})
    captions = [f"a photo of a {label}." for label in labels]
    def read(row):
        with Image.open(row["path"]) as im:
            return im.convert("RGB")
    batch = [read(r) for r in records[:10]]
    for _ in range(3):
        classify(batch, captions)
    scores, timings, predictions = [], [], []
    for i in range(0, len(records), 10):
        group = records[i:i+10]
        output, ms, peak = classify([read(r) for r in group], captions)
        timings.append(dict(ms=ms, peak_mib=peak))
        scores.extend(output)
        for r, v in zip(group, output):
            pred = labels[max(range(len(v)), key=v.__getitem__)]
            predictions.append(dict(file=r["file"], expected=r["label"], prediction=pred,
                                    correct=pred == r["label"]))
    retrieval = []
    for j, label in enumerate(labels):
        order = sorted(range(len(records)), key=lambda i: -scores[i][j])
        retrieval.append(dict(label=label, top=records[order[0]]["file"],
                              hits_at_5=sum(records[i]["label"]==label for i in order[:5])))
    return dict(timings=timings, predictions=predictions, retrieval=retrieval)


def speech(weights, records):
    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    model = WhisperForConditionalGeneration.from_pretrained(
        weights, local_files_only=True, use_safetensors=True).eval().cuda()
    processor = WhisperProcessor.from_pretrained(weights, local_files_only=True)
    outputs = []
    for row in records:
        with wave.open(str(row["path"]), "rb") as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
                raise ValueError("Expected 16 kHz mono signed PCM16 WAV")
            if not 0 < f.getnframes() <= 30*16000:
                raise ValueError("Expected an audio clip no longer than 30 seconds")
            samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype("float32") / 32768
        reference = normalize(row["text"])
        if not reference or row["language"] not in ("zh", "en"):
            raise ValueError("Provide language zh/en and reference transcript")
        x = processor(samples, sampling_rate=16000, return_tensors="pt", return_attention_mask=True).to("cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            ids = model.generate(**x, language=row["language"], task="transcribe", do_sample=False)
        torch.cuda.synchronize()
        ms = (time.perf_counter()-start)*1000
        text = processor.batch_decode(ids, skip_special_tokens=True)[0]
        dist = edits(reference, normalize(text))
        outputs.append(dict(text=text, edits=dist, chars=len(reference), cer=dist/len(reference),
                            ms=ms, peak_mib=torch.cuda.max_memory_allocated()/2**20))
    return dict(clips=outputs, cer=sum(r["edits"] for r in outputs)/sum(r["chars"] for r in outputs))


def videos(classify, records, cfg):
    import cv2
    from PIL import Image
    next_event = load(directory(12)/"src/core_reference.py").next_event
    settings = [(rate, 0) for rate in cfg["fps"]] + [(0, k) for k in cfg["sample_frames"]]
    result = []
    for i, row in enumerate(records):
        events = row["events"]
        if not 3 <= len(events) <= 5 or len({e["label"] for e in events}) != len(events):
            raise ValueError("Annotate 3 to 5 distinct events")
        cap = cv2.VideoCapture(str(row["path"]))
        try:
            fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps < 2 or not 15 <= total/fps <= 30:
                raise ValueError("Expected a 15 to 30 second clip at 2 fps or higher")
            end = 0
            for e in events:
                if not end <= e["start"] < e["end"] <= total/fps:
                    raise ValueError("Check event order and timestamps")
                end = e["end"]
            labels = [e["label"] for e in events]
            for rate, count in settings:
                selected = indices(total, fps, rate, count)
                frames, gold = [], []
                for k in selected:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Cannot decode frame {k}")
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    gold.append(next((e["label"] for e in events if e["start"] <= k/fps < e["end"]), "other"))
                choices = labels + ["other"]
                scores, ms, peak = classify(frames, [e["caption"] for e in events] + ["an idle scene"])
                pred = [choices[max(range(len(v)), key=v.__getitem__)] for v in scores]
                result.append(dict(clip=i, rate=rate, frames=selected, times=[k/fps for k in selected],
                                   gold=gold, observed=pred, correct=sum(a==b for a,b in zip(gold,pred)),
                                   sampled_next=next_event(gold, labels), next=next_event(pred, labels),
                                   reversed_next=next_event(pred[::-1], labels), ms=ms, peak_mib=peak))
        finally:
            cap.release()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["image", "audio", "video"])
    p.add_argument("--weights-root", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    lab = directory(12 if args.kind == "video" else 11)
    cfg = json.loads((lab / "config.json").read_text(encoding="utf8"))["target"]
    count = cfg["images" if args.kind == "image" else "clips"]
    records = read_records(args.kind, count)
    if args.smoke:
        records = records[:10 if args.kind == "image" else 1]
    from minigpt_lab import device_for
    env = {}
    device_for("h100", env)
    out = lab / "outputs/media_h100" / (args.kind + ("_smoke" if args.smoke else ""))
    out.mkdir(exist_ok=False, parents=True)
    dump(out/"config.json", dict(cfg, inputs=len(records)))
    if args.kind == "audio":
        result = speech(args.weights_root / "whisper-tiny", records)
    else:
        classify = clip_backend(args.weights_root / "clip-vit-base-patch32")
        result = images(classify, records) if args.kind == "image" else videos(classify, records, cfg)
    dump(out/"metrics.json", dict(environment=env, result=result))


if __name__ == "__main__":
    main()
