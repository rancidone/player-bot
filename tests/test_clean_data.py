import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from clean_data import export, human_clips
from sessions import Session, read_session, recording_fingerprint, targets
from studio.catalog import annotate_run


class HumanClipTests(unittest.TestCase):
    def test_model_and_excluded_rows_break_both_memory_and_response_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "takeover"
            flags = [
                {},
                {"teacher": True},
                {"teacher": True},
                {"teacher": False},
                {"teacher": True},
                {"teacher": True, "edited": True},
                {"teacher": True},
                {"teacher": True},
                {"teacher": True, "bad": True},
                {"teacher": True, "skip": True},
            ]
            with Session(path, "policy") as run:
                for idx, flag in enumerate(flags):
                    run.append(
                        Image.new("RGB", (16, 16)),
                        idx / 12,
                        ["select"],
                        [idx / 10, 0],
                        hud=[1],
                        world={"targets": [[0.5, 0.5]]},
                        events=["target_selected"],
                        **flag,
                    )
            (path / "bookmarks.json").write_text(
                json.dumps([{"start": 1, "end": 7, "tag": "test"}])
            )
            clips = list(human_clips(path))
            self.assertEqual([start for start, _ in clips], [1, 5, 6])
            info, raw = read_session(path)
            self.assertIsNone(targets(info, raw)[4])
            self.assertEqual(targets(info, raw)[5], (["select"], [0.5, 0]))
            _, (info, corrected, marks) = clips[1]
            self.assertTrue(corrected[0]["edited"])
            self.assertEqual(targets(info, corrected), [(["select"], [0.5, 0])])
            self.assertEqual(marks[0]["end"], 0)
            for start, (info, rows, marks) in (clips[0], clips[2]):
                self.assertTrue(
                    all(
                        set(r) == {"frame", "time", "keys", "aim", "teacher"}
                        for r in rows
                    )
                )
                self.assertEqual(
                    targets(info, rows), [(["select"], [(start + 1) / 10, 0]), None]
                )
                self.assertIn(
                    {"start": 0, "end": 1, "tag": "test", "use": "practice"}, marks
                )

    def test_export_keeps_corrected_responses_and_original_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / "runs" / "example"
            capture.parent.mkdir()
            with Session(capture, "human") as run:
                for index in range(3):
                    run.append(Image.new("RGB", (16, 16)), index / 12, [], (0.5, 0.5))
            info, original = read_session(capture)
            fingerprint = recording_fingerprint(capture, info, original)

            request = {"index": 2, "edited": True, "teacher": True, "keys": ["select"], "aim": [0.3, 0.4]}
            annotate_run(capture, request)
            split = root / "split.json"
            split.write_text(json.dumps({"train": [capture.name], "valid": [], "test": []}))
            out = root / "export"
            manifest = export(capture.parent, split, out)
            self.assertEqual([(clip["first"], clip["responses"]) for clip in manifest], [(0, 1), (2, 1)])
            info, rows = read_session(out / manifest[-1]["path"])
            self.assertEqual(info["original_fingerprint"], fingerprint)
            self.assertEqual(targets(info, rows), [(["select"], [0.3, 0.4])])

            annotate_run(capture, {"index": 2, "edited": False, "teacher": None, "keys": [], "aim": [0.5, 0.5]})
            self.assertEqual(read_session(capture)[1], original)
