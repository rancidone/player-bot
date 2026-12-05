"""Integration-specific recording, training, and checkpoint behavior."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch

from action_schema import ActionSchema, DEFAULT_SCHEMA, FPS
from clean_data import human_clips
from policy.model import Player, PolicyState, load_model, move_class
from policy.train import train
from sessions import Session, read_session, session_schema
from studio.catalog import annotate_run
from studio.suggestions import reference_directories


PANEL = ActionSchema("test-panel", ("confirm", "cancel"))


class IntegrationSchemaTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def record(self, name, schema, shade):
        path = self.root / name
        image = Image.new("RGB", (48, 32), (shade, 25, 70))
        with Session(path, "human", schema=schema) as run:
            for i in range(4):
                run.append(image, i / FPS, [schema.actions[i % len(schema.actions)]], (0.5, 0.5))
        return path

    def test_recording_schema_survives_cleaning_and_drives_review(self):
        panel = self.record("panel", PANEL, 10)
        matching = self.record("another-panel", PANEL, 15)
        self.record("lesson", DEFAULT_SCHEMA, 20)
        self.assertEqual(list(reference_directories(panel)), [matching])
        _, (manifest, _, _) = next(human_clips(panel))
        self.assertEqual(session_schema(manifest), PANEL)
        annotate_run(panel, {"index": 0, "keys": ["cancel"], "edited": True})
        info, rows = read_session(panel)
        self.assertEqual(session_schema(info), PANEL)
        self.assertEqual(rows[0]["keys"], ["cancel"])
        with self.assertRaisesRegex(ValueError, "outside"):
            annotate_run(panel, {"index": 0, "keys": ["select"]})
        self.assertEqual(read_session(panel)[1][0]["keys"], ["cancel"])

    def test_panel_training_and_inference_use_the_recorded_vocabulary(self):
        teaching = self.root / "train"
        with Session(teaching, "policy", schema=PANEL) as run:
            run.append(Image.new("RGB", (48, 32), (30, 25, 70)), 0, ["confirm"], (0.5, 0.5), teacher=False)
        annotate_run(teaching, {"index": 0, "keys": ["cancel"], "edited": True, "teacher": True})
        validation = self.record("validation", PANEL, 45)
        for gru_dim in (0, 16):
            with self.subTest(gru_dim=gru_dim):
                output = self.root / f"panel-{gru_dim}.pt"
                train([teaching], validation, output, epochs=1, width="small", gru_dim=gru_dim, steps_per_epoch=1)
                model = load_model(output)
                self.assertEqual(model.schema, PANEL)
                self.assertIsNone(model.movement)
                metadata = torch.load(output, map_location="cpu", weights_only=True)
                history = metadata["training_history"][-1]
                self.assertEqual(metadata["move_head"], "none")
                self.assertEqual(history["move_head"], metadata["move_head"])
                self.assertGreater(history["train_loss"], 0)
                state = PolicyState(model)
                state.step(Image.new("RGB", (48, 32)))
                self.assertEqual(set(state.proposal()[2]), set(PANEL.actions))
        with self.assertRaisesRegex(ValueError, "different action schema"):
            train([teaching], validation, self.root / "resumed.pt", start=self.legacy_checkpoint())

    def test_directional_actions_can_appear_in_any_order(self):
        schema = ActionSchema("rover", ("activate", "east", "north", "west", "south"),
                              movement=("north", "west", "south", "east"))
        model = Player(width="small", gru_dim=0, schema=schema).eval()
        with torch.no_grad():
            model.keyboard[-1].weight.zero_()
            model.keyboard[-1].bias.zero_()
            model.movement[-1].weight.zero_()
            model.movement[-1].bias.zero_()
            model.movement[-1].bias[8] = 10  # right and down
        keys, _ = PolicyState(model).step(Image.new("RGB", (48, 32)))
        self.assertEqual(keys, ["east", "south"])
        self.assertEqual(move_class(torch.tensor([[0, 1, 0, 0, 1]]), model.move_columns).item(), 8)

    def test_training_refuses_same_width_controls_from_another_integration(self):
        teaching = self.record("train", PANEL, 30)
        other = ActionSchema("other-panel", PANEL.actions)
        validation = self.record("validation", other, 45)
        output = self.root / "mixed.pt"
        with self.assertRaisesRegex(ValueError, "different action schema"):
            train([teaching], validation, output, epochs=1)
        self.assertFalse(output.exists())

    def test_legacy_checkpoint_keeps_the_default_schema(self):
        self.assertEqual(load_model(self.legacy_checkpoint()).schema, DEFAULT_SCHEMA)

    def test_legacy_480x320_checkpoint_keeps_the_coarse_grid(self):
        checkpoint = self.legacy_checkpoint()
        state = torch.load(checkpoint, weights_only=True)
        state["size"] = [480, 320]
        torch.save(state, checkpoint)
        model = load_model(checkpoint)
        self.assertEqual(model.size, (480, 320))
        self.assertEqual(model.grid, (10, 15))
        self.assertEqual(PolicyState(model).history.size, (480, 320))

    def test_fine_grid_survives_training_and_checkpoint_reload(self):
        teaching = self.record("train", PANEL, 30)
        validation = self.record("validation", PANEL, 45)
        output = self.root / "fine-grid.pt"
        train([teaching], validation, output, epochs=1, steps_per_epoch=1, width="small",
              gru_dim=16, vision_resolution="480x320-fine")
        model = load_model(output)
        self.assertEqual(model.size, (480, 320))
        self.assertEqual(model.grid, (20, 30))
        policy = PolicyState(model)
        with torch.inference_mode():
            frames, _ = policy._inputs(Image.new("RGB", model.size), None)
            logits = model._run(frames, decode=False)["aim_logits"]
        self.assertEqual(logits.shape, (1, 600))
        _, aim, _ = policy.sample(Image.new("RGB", model.size))
        self.assertTrue(all(0 <= value <= 1 for value in aim))

    def legacy_checkpoint(self):
        model = Player(width="small", gru_dim=0)
        path = self.root / "legacy.pt"
        torch.save({
            "format": 7, "aim_head": "heatmap", "move_head": "nine", "keys": list(DEFAULT_SCHEMA.actions),
            "hud_keys": [], "memory": list(model.memory), "width": model.width, "gru_dim": model.gru_dim,
            "ratio": 1.5, "weights": model.state_dict(),
        }, path)
        return path
