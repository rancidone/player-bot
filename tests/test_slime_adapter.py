import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from action_schema import ActionSchema
from integrations.slime import SCHEMA, capture_bindings, import_recording
from integrations.slime.runtime import LivePolicy
from sessions import read_session, session_schema


class SlimeAdapterTests(unittest.TestCase):
    def test_live_policy_translates_generic_actions_back_to_runner_bindings(self):
        controls = (*SCHEMA.movement, "example_input")
        bindings = capture_bindings(controls)
        schema = ActionSchema(SCHEMA.id, tuple(bindings.values()), SCHEMA.movement)
        model = SimpleNamespace(schema=schema, ratio=1.5, adapter_data={})
        action = bindings["example_input"]
        with patch("integrations.slime.runtime.load_model", return_value=model), \
             patch("integrations.slime.runtime.PolicyState") as state:
            state.return_value.sample.return_value = ([action], [0.3, 0.5], {action: 0.75})
            self.assertEqual(LivePolicy("unused.pt", controls).sample(None),
                             (["example_input"], [0.3, 0.5], {"example_input": 0.75}))

    def test_import_keeps_only_public_labels_and_review_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / "capture"
            capture.mkdir()
            (capture / "session.json").write_text(json.dumps({
                "source": "policy", "fps": 12, "build": "private-build", "checkpoint": "local-model.pt",
                "controls": [*SCHEMA.movement, "fire", "dash", "unsupported"],
            }))
            frame = Image.new("RGB", (24, 24), "blue")
            frame.save(capture / "frame.jpg")
            row = {
                "frame": "frame.jpg", "time": 0, "keys": ["move_up", "fire"], "aim": [0.3, 0.4],
                "teacher": True, "hud": [1], "world": {"example": 1}, "events": ["example"],
            }
            other = {**row, "time": 0.08333, "keys": ["dash", "unsupported"], "teacher": False}
            samples = capture / "samples.jsonl"
            samples.write_text(json.dumps(row) + "\n" + json.dumps(other) + "\n")

            output = root / "output"
            self.assertEqual(import_recording(capture, output), 2)
            info, rows = read_session(output)
            self.assertEqual(session_schema(info), SCHEMA)
            self.assertEqual(info["source"], "policy")
            self.assertNotIn("checkpoint", info)
            self.assertNotIn("build", info)
            self.assertEqual(rows[0], {
                "frame": "000000.jpg", "time": 0, "keys": ["move_up", "primary"], "aim": [0.3, 0.4],
                "teacher": True,
            })
            self.assertEqual(rows[1]["keys"], ["dash"])
            self.assertFalse(rows[1]["teacher"])
            self.assertTrue(rows[1]["skip"])

            full = root / "full"
            self.assertEqual(import_recording(capture, full, capture_controls=True), 2)
            info, rows = read_session(full)
            bindings = capture_bindings([*SCHEMA.movement, "fire", "dash", "unsupported"])
            self.assertEqual(session_schema(info).actions, tuple(bindings.values()))
            self.assertEqual(rows[1]["keys"], sorted((bindings["dash"], bindings["unsupported"])))
            self.assertTrue(all(key.startswith("button_") for key in rows[1]["keys"]))
            self.assertNotIn("skip", rows[1])

            samples.write_text(json.dumps(row) + "\n" + json.dumps({**other, "aim": [0.4, 2]}) + "\n")
            failed = root / "invalid"
            with self.assertRaisesRegex(ValueError, "Capture row 2"):
                import_recording(capture, failed)
            self.assertFalse(failed.exists())
