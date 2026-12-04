from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from policy.eval import LossMeter, loss_text
from jobs import JobStore
from studio.analytics import _collect_train_jobs, epoch_losses, training_metrics
from training_events import encode_training_event, output_text

OLD_EPOCH = (
    "Epoch  3 | key F1 0.61 (move 0.55) | mean aim error 7.2% "
    "| [target] 40 frames, movement match 50%, aim error 3.0% | pick 0.123 ★ (12.3s)"
)
NEW_EPOCH = (
    "Epoch  4 | key F1 0.62 (move 0.56) | mean aim error 7.0% "
    "| [target] 40 frames, movement match 52%, aim error 2.9% "
    "| loss train 1.2345 (keys 0.5000 move 0.3000 aim 0.4345) valid 1.4000 (keys 0.6000 move 0.4000 aim 0.4000) "
    "| pick 0.130 (11.0s)"
)
BEFORE = "Before learning | key F1 0.10 (move 0.20) | mean aim error 30.0% | loss valid 2.5000 (keys 1.0000 move 1.0000 aim 0.5000)"


class LossMeterTests(unittest.TestCase):
    def test_means_weight_each_batch_by_its_frames(self):
        meter = LossMeter()
        # Batch means 1.0 over 3 frames and 3.0 over 1 frame: the frame mean is 1.5, not 2.0.
        meter.add_demonstrated({"keys": torch.tensor(1.0), "move": torch.tensor(0.5), "aim": 2.0}, torch.tensor(3))
        meter.add_demonstrated({"keys": torch.tensor(3.0), "move": torch.tensor(0.5), "aim": 2.0}, 1)
        self.assertEqual(meter.parts(), {"keys": 1.5, "move": 0.5, "aim": 2.0})
        self.assertAlmostEqual(meter.total(), 4.0)

    def test_terms_keep_their_order_and_own_frame_counts(self):
        meter = LossMeter()
        meter.add("see", 0.2, 10)
        meter.add_demonstrated({"keys": 1.0, "move": 1.0, "aim": 1.0}, 2)
        self.assertEqual(list(meter.parts()), ["keys", "move", "aim", "see"])
        self.assertAlmostEqual(meter.total(), 3.2)

    def test_empty_meter_has_no_loss(self):
        self.assertEqual(LossMeter().parts(), {})
        self.assertEqual(LossMeter().total(), float("inf"))


class LossTextTests(unittest.TestCase):
    def test_both_sides_with_terms(self):
        text = loss_text({"keys": 0.5, "move": 0.25}, {"keys": 0.75, "move": 0.5})
        self.assertEqual(text, "loss train 0.7500 (keys 0.5000 move 0.2500) valid 1.2500 (keys 0.7500 move 0.5000)")

    def test_missing_or_infinite_sides_are_left_out(self):
        self.assertEqual(loss_text(valid={"keys": 1.0}), "loss valid 1.0000 (keys 1.0000)")
        self.assertEqual(loss_text({}, {"keys": float("inf")}), "")

    def test_round_trips_through_the_studio_parser(self):
        line = f"Epoch  1 | key F1 0.50 (move 0.40) | mean aim error 9.0% | {loss_text({'keys': 1.0}, {'keys': 2.0})} | pick 0.1 (1.0s)"
        self.assertEqual(epoch_losses(line), {"train": (1.0, {"keys": 1.0}), "valid": (2.0, {"keys": 2.0})})


class EpochLineTests(unittest.TestCase):
    def test_old_lines_parse_without_losses(self):
        (point,) = training_metrics([OLD_EPOCH])
        self.assertEqual((point["epoch"], point["f1"], point["move"], point["aim"], point["best"]), (3, 0.61, 0.55, 7.2, True))
        self.assertIsNone(point["train_loss"])
        self.assertIsNone(point["valid_loss"])

    def test_new_lines_carry_train_and_valid_loss(self):
        base, point = training_metrics([BEFORE, NEW_EPOCH])
        self.assertEqual((point["epoch"], point["f1"], point["aim"], point["best"]), (4, 0.62, 7.0, False))
        self.assertEqual(point["train_loss"], 1.2345)
        self.assertEqual(point["valid_loss"], 1.4)
        self.assertEqual(point["train_loss_parts"], {"keys": 0.5, "move": 0.3, "aim": 0.4345})
        self.assertEqual(point["valid_loss_parts"], {"keys": 0.6, "move": 0.4, "aim": 0.4})
        self.assertEqual(base["epoch"], 0)
        self.assertIsNone(base["train_loss"])
        self.assertEqual(base["valid_loss"], 2.5)


class StructuredTrainingEventTests(unittest.TestCase):
    def test_studio_reads_structured_points_and_still_reads_plain_text_epochs(self):
        point = {"epoch": 4, "f1": 0.625, "move": 0.58, "aim": 6.75, "best": True,
                 "train_loss": 1.3, "valid_loss": 1.52, "train_loss_parts": {"keys": 1.3},
                 "valid_loss_parts": {"keys": 1.52}}
        line = encode_training_event("epoch", "New display text", metrics=point)
        old, new = training_metrics([OLD_EPOCH, line])
        self.assertEqual(old["epoch"], 3)
        self.assertEqual(new, point)
        self.assertEqual(output_text(line), "New display text")
        self.assertEqual(output_text(OLD_EPOCH), OLD_EPOCH)

    def test_saved_metrics_and_bookmark_tags_do_not_depend_on_log_punctuation(self):
        with TemporaryDirectory() as directory:
            store = JobStore(Path(directory) / "jobs.db")
            jid = store.create(["train", "runs/train", "--out", "models/demo.pt"])
            tags = [{"tag": "precision | timing", "frames": 12, "move": 50.25, "aim": 2.75, "keys": []}]
            empty_tag = {"tag": "skipped", "frames": 0, "move": None, "aim": None, "keys": []}
            scores = {"f1": {"v": 0.6, "lo": 0.52, "hi": 0.65}}
            store.append(jid, 0, [
                encode_training_event("plan", "Running training", epochs=12, steps_per_epoch=8, gru_dim=64),
                encode_training_event("epoch", "Good epoch", metrics={"epoch": 1, "tags": [*tags, empty_tag]}),
                encode_training_event("epoch", "Later epoch", metrics={"epoch": 2, "tags": []}),
                encode_training_event("saved", "Saved this checkpoint", epoch=1, scores=scores),
            ])
            (job,) = _collect_train_jobs(store, {})
        self.assertEqual((job["arch"], job["target_epochs"], job["steps_per_epoch"]), ("GRU(64)", 12, 8))
        self.assertEqual((job["saved_epoch"], job["saved_line"], job["tags"]), (1, "Saved this checkpoint", tags))
        self.assertEqual(job["points"][0]["tags"], [*tags, empty_tag])
        self.assertEqual(job["valid_ci"], {"f1": [0.6, 0.52, 0.65]})


if __name__ == "__main__":
    unittest.main()
