"""Optional network step to reproduce the public-media controls. No uploads."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import wave

from atlas import directory, dump

REV="0ecd59e6c3eb60bae5e124ec827f60d5f8e2a2d1"
AUDIO={
    "test.clean":("f9b7d4171ec2790c","a6fa5da4f5d77d07b8d504a4ceb2785a43d81d9f40478a6e1cd16828b780b2fe"),
    "test.other":("8c8cf4aa8ad73042","3d06b56e2701fa5036555cc677a0bbe07b521d04d4c3e333f4a75f4d4b675b7b")
}


def videos():
    return json.loads(Path(__file__).with_name("videos.json").read_text(encoding="utf8"))


def fetch(path,url,sha256):
    import requests
    if path.exists():
        data=path.read_bytes()
    else:
        headers={"User-Agent":"SelfLLM-Education/1.0 (https://github.com/skifffes/SelfLLM) python-requests/2"}
        response=requests.get(url,headers=headers,timeout=120)
        response.raise_for_status()
        data=response.content
        time.sleep(4)
    if hashlib.sha256(data).hexdigest()!=sha256:
        raise ValueError(f"Digest mismatch for {path.name}")
    if not path.exists():
        path.write_bytes(data)


def prepare_audio(root):
    import pyarrow.parquet as pq
    records=[]
    for mode,(suffix,digest) in AUDIO.items():
        name=f"{mode}-00000-of-00001-{suffix}.parquet"
        path=root/name
        fetch(path,f"https://huggingface.co/datasets/sanchit-gandhi/librispeech_asr_dummy/resolve/{REV}/data/{name}",digest)
        count=0
        for row in pq.read_table(path).to_pylist():
            audio=row["audio"]["bytes"]
            if not audio:
                continue
            wav=root/f"{mode}{count}.wav"
            if not wav.exists():
                subprocess.run(["ffmpeg","-loglevel","error","-i","pipe:0","-ar","16000","-ac","1",
                                "-c:a","pcm_s16le","-n",str(wav)],input=audio,check=True)
            with wave.open(str(wav),"rb") as f:
                seconds=f.getnframes()/f.getframerate()
            if not 1<=seconds<=30:
                raise ValueError("Check audio duration against the pinned dataset")
            records.append(dict(file=wav.name,split=mode,seconds=seconds,id=row["id"],
                                language="en",text=row["text"],license="CC BY 4.0"))
            count+=1
            if count==10:
                break
    assert len(records)==20
    dump(root/"speech.json",records)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=["audio","video"])
    parser.add_argument("--cache-av1",action="store_true",help="Use a machine with AV1 support")
    args=parser.parse_args()
    root=directory(11 if args.kind=="audio" else 12)/"data/public"
    root.mkdir(parents=True,exist_ok=True)
    if args.kind=="audio":
        prepare_audio(root)
    else:
        for video in videos():
            assert Path(video["file"]).name==video["file"]
            assert video["source"].startswith("https://upload.wikimedia.org/")
            fetch(root/video["file"],video["source"],video["sha256"])
            if args.cache_av1 and video["file"] in {"v1_0.webm","v1_3.webm"}:
                import numpy as np
                from .vision import fetch_frames
                cache=(root/video["file"]).with_suffix(".npz")
                if not cache.exists():
                    frames=np.stack([np.asarray(x) for x in fetch_frames(video)])
                    np.savez_compressed(cache,frames=frames,sha256=video["sha256"],start=video["start"])
