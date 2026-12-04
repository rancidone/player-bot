"""Regression tests for evidence, review decisions, and the training/evaluation split."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from curation import automatic_bookmarks, logged_moments
from policy.data import Examples, SequenceExamples
from policy.eval import tag_events
from sessions import FPS, KEYS, Session, read_bookmarks, update_bookmark
from studio.suggestions import event_queue, learned_rejections, reject_suggestion


class BookmarkReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name) / "run"
        events = {0: ["spawn"], 24: ["new_event", "new_event", "dismissed"], 25: ["new_event"]}
        with Session(self.run, "human") as run:
            frame = Image.new("RGB", (32, 32))
            for i in range(32):
                run.append(frame, i / FPS, ["select"], (0.5, 0.5), events=events.get(i, []))

    def test_independent_event_reviews_and_persistent_evidence(self):
        first, event, hit, neighbor = event_queue(self.run)
        self.assertEqual((first["start"], first["end"]), (0, 0))
        self.assertEqual((event["start"], event["end"], event["count"]), (0, 23, 2))
        evidence = {k: event[k] for k in ("source", "event", "event_frame")}
        saved, = update_bookmark(self.run, 4, 10, "reviewed", use="analysis", **evidence)
        self.assertEqual(saved["event_count"], 2)
        self.assertEqual(event_queue(self.run), [first, hit, neighbor])
        edited, = update_bookmark(self.run, 6, 8, "renamed", replace=saved, use="practice")
        self.assertEqual(edited["event_frame"], 24)
        with self.assertRaises(ValueError):
            update_bookmark(self.run, 3, 8, "stale", replace=saved)
        for _ in range(2):
            reject_suggestion(self.run, hit["start"], hit["end"], hit["focus"], hit["tag"],
                              source="game_event", event="dismissed", event_frame=24)
        self.assertEqual(event_queue(self.run), [first, neighbor])
        self.assertEqual(learned_rejections(self.run, "dismissed"), [])
        with self.assertRaises(ValueError):
            update_bookmark(self.run, 4, 10, "fake", source="game_event", event="dismissed", event_frame=25)
        self.assertEqual(read_bookmarks(self.run), [edited])
        update_bookmark(self.run, 6, 8, "renamed", remove=True, **evidence)
        self.assertEqual(event_queue(self.run), [first, event, neighbor])

    def test_focus_and_validation_for_adjacent_legacy_and_analysis_spans(self):
        legacy = {"start": 4, "end": 7, "tag": "action"}
        (self.run / "bookmarks.json").write_text(json.dumps([legacy]))
        update_bookmark(self.run, 8, 11, "action", source="learned", use="analysis")
        data = Examples(self.run, size=(32, 32), focus_tag="action")
        self.assertEqual(data.focus_examples, 4)
        seq = SequenceExamples(self.run, size=(32, 32), seq_len=4, focus_tag="action")
        self.assertEqual(seq.focus_examples, 1)
        keys = np.zeros((32, len(KEYS)), dtype=bool)
        keys[:, KEYS.index("select")] = True
        pressed = [(data, np.ones(32, dtype=bool), keys, keys)]
        self.assertEqual(tag_events(pressed)["action"][0][:3], ("select", 2, 2))

    def test_legacy_overlap_covers_only_one_nearby_event(self):
        update_bookmark(self.run, 0, 30, "new_event")
        pending = [s for s in event_queue(self.run) if s["event"] == "new_event"]
        self.assertEqual([s["event_frame"] for s in pending], [24])


class AutomaticBookmarkTests(unittest.TestCase):
    def setUp(self):
        self.info = {"source": "human"}
        self.rows = [
            {"frame": "frame.jpg", "time": i / FPS, "keys": ["move_up"], "aim": [0.5, 0.5], "events": []}
            for i in range(240)
        ]

    def automatic(self, saved=()):
        return automatic_bookmarks(self.info, self.rows, logged_moments(self.rows), saved)

    def reviewed_targets(self):
        for frame in (48, 96, 144):
            self.rows[frame]["events"] = ["target_selected"]
            self.rows[frame]["keys"] = ["select"]
        return [
            {"source": "game_event", "event": "target_selected", "tag": "selection",
             "event_frame": i, "start": i - 6, "end": i - 1, "use": "practice"}
            for i in (48, 96)
        ]

    def test_bounded_diverse_and_deterministic(self):
        for row in self.rows[24:]:
            row["events"] = ["target_selected", "target_selected"]
        clips = self.automatic()
        self.assertEqual(clips, self.automatic())
        self.assertEqual(len(clips), 4)
        self.assertEqual([clips[0]["event_frame"], clips[-1]["event_frame"]], [24, 239])
        for bookmark in clips:
            self.assertEqual((bookmark["use"], bookmark["event_count"]), ("analysis", 2))
        self.assertTrue(all(a["event_frame"] < b["start"] for a, b in zip(clips, clips[1:])))

    def test_quality_gates(self):
        saved = self.reviewed_targets()
        self.assertEqual(self.automatic(saved)[-1]["use"], "practice")
        for field, value in (("skip", True), ("bad", True), ("teacher", False)):
            with self.subTest(field=field):
                self.rows[143][field] = value
                self.assertEqual(self.automatic(saved)[-1]["use"], "analysis")
                del self.rows[143][field]

    def test_new_event_learns_only_from_independent_reviewed_examples(self):
        saved = self.reviewed_targets()
        self.assertTrue(all(b["use"] == "analysis" for b in self.automatic()))
        self.assertTrue(all(b["use"] == "analysis" for b in self.automatic(saved[:1])))
        self.assertTrue(all(b["use"] == "practice" for b in self.automatic(saved)))
        self.rows[144]["keys"] = ["move_down"]
        self.assertEqual(self.automatic(saved)[-1]["use"], "analysis")

    def test_training_uses_effective_bookmarks_and_persistent_overrides(self):
        self.rows[24]["events"] = ["target_selected", "target_visible"]
        self.rows[97]["events"] = ["new_event"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            Image.new("RGB", (32, 32)).save(path / "frame.jpg")
            (path / "session.json").write_text(json.dumps({**self.info, "format": 3}))
            (path / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows))
            self.assertEqual(Examples(path, size=(32, 32), all_practice=True).focus_examples, 0)
            update_bookmark(path, 4, 18, "my clip", source="game_event", use="practice",
                            event="target_selected", event_frame=24)
            reject_suggestion(path, 0, 23, 24, "target_visible", source="game_event",
                              event="target_visible", event_frame=24)
            ds = Examples(path, size=(32, 32), all_practice=True)
            self.assertEqual(ds.focus_examples, 15)
            self.assertEqual({b["tag"] for b in ds.bookmarks}, {"my clip", "new_event"})
            self.assertGreater(SequenceExamples(path, size=(32, 32), all_practice=True).focus_examples, 0)


if __name__ == "__main__":
    unittest.main()
