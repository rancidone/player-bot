import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch

from clean_data import human_clips
from integrations.slime import SCHEMA, import_recording
from integrations.slime.whims import load_whim_head, sample_whim, train_whims
from player import main
from policy.config import FORMAT
from policy.model import Player, load_model
from policy.train import train
from sessions import Session, read_session, targets


def offer_menu():
    shield = {"id": "shield", "slot": "example-slot", "tags": ["sample-feature-a"], "affordable": True}
    attack = {"id": "attack", "slot": "example-slot", "tags": ["sample-feature-b"], "affordable": True}
    return {
        "page": "statue", "phase": "offer", "offers": [shield, attack, {**shield, "id": "locked", "affordable": False}],
        "hp": 2, "max_hp": 3, "mana": 30, "active_ids": [], "aspect": "example-context",
        "cost": {"kind": "example-unit", "amount": 0},
    }


class SlimeWhimTests(unittest.TestCase):
    def test_import_retains_only_statue_metadata_and_breaks_imitation_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture, output = root / "capture", root / "imported"
            capture.mkdir()
            (capture / "session.json").write_text(json.dumps({"source": "human", "fps": 12}))
            Image.new("RGB", (48, 32)).save(capture / "frame.jpg")
            menu = {**offer_menu(), "private_path": "local-only", "close_at": [0.5, 0.7]}
            menu["offers"][0]["at"] = [0.25, 0.4]
            observed = [None, None, menu, {**menu, "phase": "claimed", "chosen_id": "shield"}, None, None]
            rows = [
                {"frame": "frame.jpg", "time": i / 12, "aim": [0.5, 0.5],
                 "keys": ["fire"] if i == 3 else ["move_right"], "menu": seen}
                for i, seen in enumerate(observed)
            ]
            (capture / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(import_recording(capture, output), 6)
            info, rows = read_session(output)
            self.assertTrue(rows[2]["skip"] and rows[3]["skip"])
            self.assertEqual(rows[3]["menu"]["chosen_id"], "shield")
            self.assertNotIn("private_path", rows[2]["menu"])
            self.assertNotIn("at", rows[2]["menu"]["offers"][0])
            self.assertEqual(rows[2]["menu"]["offers"], [
                {**offer, "replaces": ""} for offer in offer_menu()["offers"]
            ])
            self.assertEqual(rows[2]["menu"]["cost"], offer_menu()["cost"])
            self.assertIsNone(targets(info, rows)[1])
            self.assertEqual([start for start, _ in human_clips(output)], [0, 4])

    def test_training_and_cli_sample_the_learned_distribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = Player(width="small", gru_dim=0, schema=SCHEMA)
            parent, fitted = root / "parent.pt", root / "whims.pt"
            torch.save({
                "format": FORMAT, "aim_head": "heatmap", "move_head": "nine", "action_schema": SCHEMA.to_dict(),
                "keys": list(SCHEMA.actions), "hud_keys": [], "width": "small", "gru_dim": 0,
                "memory": list(model.memory), "ratio": 1.5, "weights": model.state_dict(),
                "adapters": {"another-game": {"version": 1}, SCHEMA.id: {"whim_head": {"version": 1}}},
            }, parent)
            with self.assertRaisesRegex(ValueError, "Refit the version 1"):
                load_whim_head(parent)
            menu = offer_menu()
            outcomes = root / "outcomes.jsonl"
            outcomes.write_text("".join(
                json.dumps({"menu": menu, "chosen_id": picked, "reward": value}) + "\n"
                for picked, value in (("shield", 1), ("attack", -1), (None, 0))
            ))
            self.assertEqual(train_whims(outcomes, parent, fitted, epochs=160), 3)
            head = load_whim_head(fitted)
            rng = torch.Generator().manual_seed(12)
            draws = [sample_whim(head, menu, generator=rng) for _ in range(60)]
            self.assertEqual({draw["chosen_id"] for draw in draws}, {"shield", "attack", None})
            odds = {option["id"]: option["probability"] for option in draws[0]["options"]}
            self.assertGreater(odds["shield"], odds[None])
            self.assertGreater(odds[None], odds["attack"])
            core = load_model(fitted)
            self.assertEqual(core.adapter_data["another-game"], {"version": 1})
            self.assertEqual(set(core.state_dict()), set(model.state_dict()))
            for name, tensor in model.state_dict().items():
                torch.testing.assert_close(core.state_dict()[name].cpu(), tensor)

            run = root / "offer"
            with Session(run, "human", schema=SCHEMA) as session:
                session.append(Image.new("RGB", (48, 32)), 0, [], (0.5, 0.5), menu=menu)
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(["sample-whim", str(run), "--frame", "0", "--model", str(fitted)]), 0)
            self.assertIn(json.loads(stdout.getvalue())["chosen_id"], odds)

            gameplay_runs = [root / name for name in ("train", "valid")]
            for shade, directory in enumerate(gameplay_runs, 1):
                with Session(directory, "human", schema=SCHEMA) as session:
                    for i in range(3):
                        frame = Image.new("RGB", (48, 32), (shade * 40, 0, 0))
                        session.append(frame, i / 12, ["primary"], (0.5, 0.5))
            continued = root / "continued.pt"
            train(gameplay_runs[:1], gameplay_runs[1], continued, start=fitted, epochs=1, steps_per_epoch=1)
            continued_head = load_whim_head(continued)
            for name, tensor in head.state_dict().items():
                torch.testing.assert_close(continued_head.state_dict()[name], tensor)
