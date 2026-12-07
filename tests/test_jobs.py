"""Tests for job runner command resolution."""

import os
import sys
import unittest
from unittest.mock import patch

from jobs import TRAIN_RUNNER_ENV, resolve_worker_command
from project_settings import ROOT


class TrainRunnerHookTest(unittest.TestCase):
    def test_defaults_to_local_worker(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(TRAIN_RUNNER_ENV, None)
            cmd = resolve_worker_command(["train", "runs/a", "--valid", "runs/b", "--out", "models/m.pt"])
        self.assertEqual(cmd, [sys.executable, "-u", str(ROOT / "player.py"), "--worker",
                               "train", "runs/a", "--valid", "runs/b", "--out", "models/m.pt"])

    def test_uses_train_runner_hook_only_for_train(self):
        with patch.dict(os.environ, {TRAIN_RUNNER_ENV: "python3 -u custom_runner.py"}, clear=False):
            train_cmd = resolve_worker_command(["train", "runs/a", "--out", "models/m.pt"])
            play_cmd = resolve_worker_command(["play", "--model", "models/m.pt"])
        self.assertEqual(train_cmd, ["python3", "-u", "custom_runner.py", "train", "runs/a", "--out", "models/m.pt"])
        self.assertEqual(play_cmd, [sys.executable, "-u", str(ROOT / "player.py"), "--worker",
                                    "play", "--model", "models/m.pt"])

    def test_explicit_worker_command_wins(self):
        with patch.dict(os.environ, {TRAIN_RUNNER_ENV: "custom_runner.py"}, clear=False):
            cmd = resolve_worker_command(["train"], worker_command=["echo", "hi"])
        self.assertEqual(cmd, ["echo", "hi"])


if __name__ == "__main__":
    unittest.main()
