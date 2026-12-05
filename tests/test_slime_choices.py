import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch

from clean_data import export, human_clips
from integrations.slime import SCHEMA, import_recording
from integrations.slime.choices import load_choice_head, sample_choice, train_choices
from player import main
from policy.config import FORMAT
from policy.model import Player, load_model
from policy.train import train
from sessions import Session, read_session, targets


def offer_menu():
    return {
        "phase": "offer", "features": {"c0": 0.5},
        "offers": [
            {"id": "option_a", "features": {"f0": 1}, "available": True},
            {"id": "option_b", "features": {"f1": 1}, "available": True},
            {"id": "option_c", "features": {"f0": 1}, "available": False},
        ],
    }


class SlimeChoiceTests(unittest.TestCase):
    def test_version_four_import_and_clip_export_keep_layout_and_menu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / "capture"
            capture.mkdir()
            (capture / "session.json").write_text(json.dumps({"format": 4, "source": "human", "fps": 12}))
            Image.new("RGB", (48, 32)).save(capture / "frame.jpg")
            graph = {
                "rooms": [{"id": 0, "kind": 1, "bounds": [0, 0, .4, 1]},
                          {"id": 1, "kind": 2, "bounds": [.6, 0, .4, 1]}],
                "corridors": [{"id": 0, "from": 0, "to": 1, "bounds": [.4, .4, .2, .1]}],
                "gates": [],
            }
            observation = {
                "features": {"ability_1": 1}, "layout_id": "layout_1", "corridor_id": 0,
                "position": [.5, .45], "rooms": [{"id": 0, "state": 1}, {"id": 1, "state": 0}],
                "closed_gates": [],
            }
            offer = {
                "kind": "fixture_menu", "phase": "offer", "features": {"resource": 10},
                "offers": [{"id": "visible option", "available": True, "features": {"cost": 4}}],
            }
            rows = [{"frame": "frame.jpg", "time": i / 12, "aim": [.5, .5],
                     "keys": ["move_right"], "observation": observation} for i in range(6)]
            rows[0]["layout"] = graph
            rows[2]["decision_features"] = offer
            rows[3]["decision_features"] = {**offer, "phase": "selected", "chosen_id": "visible option"}
            (capture / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            runs = root / "runs"
            run = runs / "imported"
            import_recording(capture, run)
            info, imported = read_session(run)
            self.assertEqual(info["format"], 4)
            self.assertEqual(info["layouts"], {"layout_1": graph})
            self.assertEqual(imported[4]["observation"], observation)
            decision = imported[3]["decision"]
            self.assertEqual(decision["kind"], "fixture_menu")
            self.assertEqual(decision["chosen_id"], decision["offers"][0]["id"])
            self.assertNotIn("visible option", (run / "samples.jsonl").read_text())
            split = root / "split.json"
            split.write_text(json.dumps({"train": [run.name], "valid": [], "test": []}))
            out = root / "export"
            clips = export(runs, split, out)
            second = next(clip for clip in clips if clip["first"] == 4)
            clip_info, clip_rows = read_session(out / second["path"])
            self.assertEqual(clip_info["layouts"], {"layout_1": graph})
            self.assertEqual(clip_rows[0]["observation"], observation)
            saved = [json.loads(line) for line in (out / "train/decisions/imported.jsonl").read_text().splitlines()]
            self.assertEqual([row["decision"]["phase"] for row in saved], ["offer", "selected"])
            self.assertEqual(saved[1]["decision"], decision)

    def test_import_retains_only_decision_metadata_and_breaks_imitation_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture, output = root / "capture", root / "imported"
            capture.mkdir()
            (capture / "session.json").write_text(json.dumps({"source": "human", "fps": 12}))
            Image.new("RGB", (48, 32)).save(capture / "frame.jpg")
            menu = {**offer_menu(), "private_path": "local-only", "close_at": [0.5, 0.7]}
            menu["offers"][0]["at"] = [0.25, 0.4]
            observed = [None, None, menu, {**menu, "phase": "selected", "chosen_id": "option_a"}, None, None]
            rows = [
                {"frame": "frame.jpg", "time": i / 12, "aim": [0.5, 0.5],
                 "keys": ["fire"] if i == 3 else ["move_right"], "decision": seen}
                for i, seen in enumerate(observed)
            ]
            (capture / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(import_recording(capture, output), 6)
            info, rows = read_session(output)
            self.assertTrue(rows[2]["skip"] and rows[3]["skip"])
            self.assertEqual(rows[3]["decision"]["chosen_id"], "option_a")
            self.assertEqual(rows[2]["decision"], {**offer_menu(), "chosen_id": None})
            self.assertIsNone(targets(info, rows)[1])
            self.assertEqual([start for start, _ in human_clips(output)], [0, 4])

    def test_training_and_cli_sample_the_learned_distribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = Player(width="small", gru_dim=0, schema=SCHEMA)
            parent, fitted = root / "parent.pt", root / "choices.pt"
            torch.save({
                "format": FORMAT, "aim_head": "heatmap", "move_head": "nine", "action_schema": SCHEMA.to_dict(),
                "keys": list(SCHEMA.actions), "hud_keys": [], "width": "small", "gru_dim": 0,
                "memory": list(model.memory), "ratio": 1.5, "weights": model.state_dict(),
                "adapters": {"another-game": {"version": 1}, SCHEMA.id: {"whim_head": {"version": 1}}},
            }, parent)
            with self.assertRaisesRegex(ValueError, "Refit the version 1"):
                load_choice_head(parent)
            menu = offer_menu()
            outcomes = root / "outcomes.jsonl"
            outcomes.write_text("".join(
                json.dumps({"decision": menu, "chosen_id": picked, "reward": value}) + "\n"
                for picked, value in (("option_a", 1), ("option_b", -1), (None, 0))
            ))
            self.assertEqual(train_choices(outcomes, parent, fitted, epochs=160), 3)
            head = load_choice_head(fitted)
            rng = torch.Generator().manual_seed(12)
            draws = [sample_choice(head, menu, generator=rng) for _ in range(60)]
            self.assertEqual({draw["chosen_id"] for draw in draws}, {"option_a", "option_b", None})
            odds = {option["id"]: option["probability"] for option in draws[0]["options"]}
            self.assertGreater(odds["option_a"], odds[None])
            self.assertGreater(odds[None], odds["option_b"])
            core = load_model(fitted)
            self.assertEqual(core.adapter_data["another-game"], {"version": 1})
            self.assertEqual(set(core.state_dict()), set(model.state_dict()))
            for name, tensor in model.state_dict().items():
                torch.testing.assert_close(core.state_dict()[name].cpu(), tensor)

            run = root / "offer"
            with Session(run, "human", schema=SCHEMA) as session:
                session.append(Image.new("RGB", (48, 32)), 0, [], (0.5, 0.5), decision=menu)
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(["sample-choice", str(run), "--frame", "0", "--model", str(fitted)]), 0)
            self.assertIn(json.loads(stdout.getvalue())["chosen_id"], odds)

            gameplay_runs = [root / name for name in ("train", "valid")]
            for shade, directory in enumerate(gameplay_runs, 1):
                with Session(directory, "human", schema=SCHEMA) as session:
                    for i in range(3):
                        frame = Image.new("RGB", (48, 32), (shade * 40, 0, 0))
                        session.append(frame, i / 12, ["primary"], (0.5, 0.5))
            continued = root / "continued.pt"
            train(gameplay_runs[:1], gameplay_runs[1], continued, start=fitted, epochs=1, steps_per_epoch=1)
            continued_head = load_choice_head(continued)
            for name, tensor in head.state_dict().items():
                torch.testing.assert_close(continued_head.state_dict()[name], tensor)
