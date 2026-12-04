from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch

from clean_data import export
from policy.train import train
from sessions import Session


class EvaluationLineageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cpu = torch.device("cpu")
        self.enterContext(patch("policy.train.best_device", return_value=cpu))
        self.enterContext(patch("policy.model.best_device", return_value=cpu))
        self.training = self.recording("training-copy", "first-training")
        self.validation = self.recording("validation-copy", "first-validation")
        self.new_training = self.recording("second-training")
        self.checkpoint = self.root / "first.pt"
        self.train(self.training, self.validation, self.checkpoint)

    def recording(self, name, original=None):
        directory = self.root / name
        metadata = {} if original is None else {"original_session": original}
        with Session(directory, "human", **metadata) as run:
            color = tuple(hashlib.sha256((original or name).encode()).digest()[:3])
            image = Image.new("RGB", (24, 16), color)
            for i in range(3):
                run.append(image, i / 12, ["move_right"], (0.5, 0.5))
        return directory

    def train(self, training, validation, output, **kwargs):
        with redirect_stdout(StringIO()):
            train(
                [training] if isinstance(training, Path) else training,
                validation, output, epochs=1, width="small", gru_dim=0,
                augment=False, **kwargs,
            )

    def test_ancestor_training_is_rejected_in_validation_and_test_even_for_copied_clips(self):
        self.training.rename(self.root / "archived-training")
        aliased = self.recording("later-training-copy", "first-training")
        output = self.root / "blocked.pt"
        with self.assertRaisesRegex(ValueError, r"--valid recordings.*first-training"):
            self.train(self.new_training, aliased, output, start=self.checkpoint)
        with self.assertRaisesRegex(ValueError, r"--test recordings.*first-training"):
            self.train(self.new_training, self.validation, output, start=self.checkpoint, test=aliased)
        self.assertFalse(output.exists())

    def test_raw_recording_copy_and_its_clean_export_are_rejected_after_rename(self):
        raw = self.recording("raw-recording")
        checkpoint = self.root / "raw.pt"
        self.train(raw, self.validation, checkpoint)
        copied = self.root / "raw-copies" / "renamed"
        shutil.copytree(raw, copied)
        blocked = self.root / "blocked.pt"
        with self.assertRaisesRegex(ValueError, "same split"):
            self.train(raw, copied, blocked)
        raw.rename(self.root / "moved-recording")
        with self.assertRaisesRegex(ValueError, r"--test recordings.*renamed"):
            self.train(self.new_training, self.validation, blocked, start=checkpoint, test=copied)

        split = self.root / "split.json"
        split.write_text(json.dumps({"train": [], "valid": [], "test": ["renamed"]}))
        output = self.root / "cleaned"
        (clip,) = export(copied.parent, split, output)
        with self.assertRaisesRegex(ValueError, r"--test recordings.*renamed"):
            self.train(self.new_training, self.validation, blocked, start=checkpoint, test=output / clip["path"])

    def test_legacy_checkpoint_fingerprints_accessible_raw_recordings(self):
        raw = self.recording("old-raw")
        checkpoint = self.root / "old.pt"
        self.train(raw, self.validation, checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        del state["training_history"]
        torch.save(state, checkpoint)
        copy = self.root / "renamed-raw"
        shutil.copytree(raw, copy)
        with self.assertRaisesRegex(ValueError, r"--test recordings.*renamed-raw"):
            self.train(
                self.new_training, self.validation, self.root / "blocked.pt",
                start=checkpoint, test=copy,
            )

    def test_warm_start_preserves_parent_training_and_validation_lineage(self):
        new_test = self.recording("independent")
        # Matching input and timing can belong to recordings with different viewport images.
        self.assertEqual(
            (self.training / "samples.jsonl").read_bytes(), (new_test / "samples.jsonl").read_bytes(),
        )
        later = self.root / "second.pt"
        self.train([self.training, self.new_training], self.validation, later, start=self.checkpoint, test=new_test)
        state = torch.load(later, map_location="cpu", weights_only=True)
        parent, child = state["training_history"]
        self.assertEqual(parent["training_recordings"], ["first-training"])
        self.assertEqual(child["training_recordings"], ["first-training", "second-training"])
        self.assertEqual(child["validation_recordings"], ["first-validation"])
        self.assertGreater(child["test_frames"], 0)

        newest_training = self.recording("third-training")
        newest_validation = self.recording("third-validation")
        forbidden = self.recording("copied-old-validation", "first-validation")
        with self.assertRaisesRegex(ValueError, r"--test recordings.*first-validation"):
            self.train(
                newest_training, newest_validation, self.root / "third.pt",
                start=later, test=forbidden,
            )

    def test_legacy_checkpoint_recovers_recording_names_from_saved_paths(self):
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        for entry in state["training_history"]:
            for key in ("training_recordings", "training_fingerprints",
                        "validation_recordings", "validation_fingerprints", "validation_runs"):
                del entry[key]
        torch.save(state, self.checkpoint)
        copied_train = self.recording("copied-first-training", "first-training")
        copied_valid = self.recording("copied-first-validation", "first-validation")
        new_validation = self.recording("new-validation")
        output = self.root / "blocked.pt"
        with self.assertRaisesRegex(ValueError, r"--valid recordings.*first-training"):
            self.train(self.new_training, copied_train, output, start=self.checkpoint)
        with self.assertRaisesRegex(ValueError, r"--test recordings.*first-validation"):
            self.train(self.new_training, new_validation, output, start=self.checkpoint, test=copied_valid)

    def test_legacy_checkpoint_falls_back_to_recording_basename_if_original_path_is_gone(self):
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        del state["training_history"]
        copied = self.recording("old-recording")
        paths = (
            str(self.root / "archive" / "old-recording"),
            r"C:\ARCHIVE\runs\old-recording",
            r"runs\old-recording",
        )
        for path in paths:
            with self.subTest(path=path):
                state["sessions"] = [path]
                torch.save(state, self.checkpoint)
                with self.assertRaisesRegex(ValueError, r"--test recordings.*old-recording"):
                    self.train(
                        self.new_training, self.validation, self.root / "blocked.pt",
                        start=self.checkpoint, test=copied,
                    )
