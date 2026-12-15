import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memory_qwen import cases
from media_h100 import normalize, edits, indices, read_records


class Inputs(unittest.TestCase):
    def test_latest_not_resurrected(self):
        with tempfile.TemporaryDirectory() as path:
            rows = list(cases(Path(path) / "test.sqlite", 1337, 20))
        self.assertEqual(len(rows), 80)
        for i, mode, text, _, gold, old in rows:
            if mode == "history":
                self.assertEqual(len(text.splitlines()), 40)
            if mode == "retrieval":
                self.assertEqual(gold == "未知", not text)
                self.assertEqual(i%4 in (2, 3), not text)
                if text:
                    self.assertNotIn(text.split(",")[2], old)

    def test_error_rate(self):
        self.assertEqual(normalize(" A，１。中文! "), "a1中文")
        self.assertEqual(edits("你好世界", "你好呀"), 2)
        self.assertEqual(edits("abc", ""), 3)

    def test_frame_times(self):
        for rate in [1, 2]:
            self.assertEqual(indices(450, 30, rate, 0), list(range(0, 450, 30//rate)))
        for n in [4, 8, 16]:
            frames = indices(450, 30, 0, n)
            self.assertEqual((frames[0], frames[-1], len(set(frames))), (0, 449, n))

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp, patch("media_h100.directory", return_value=Path(tmp)):
            root = Path(tmp)/"data"
            root.mkdir()
            (root/"example.wav").touch()
            manifest = root / "audio.json"
            item = {"file": "example.wav", "license": "self-recorded"}
            manifest.write_text(json.dumps([item]))
            self.assertEqual(len(read_records("audio", 1)), 1)
            for bad in [[item, item], [dict(item, license="")], [dict(item, file="../outside")]]:
                manifest.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    read_records("audio", len(bad))


if __name__ == "__main__":
    unittest.main()
