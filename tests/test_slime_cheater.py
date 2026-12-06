import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch

from integrations.slime import CAPTURE_ACTIONS
from integrations.slime.choices import train_choices
from integrations.slime.runtime import LivePolicy
from integrations.slime_cheater import ID, recording_schema, state_spec
from integrations.slime_cheater.runtime import CheaterPolicy
from policy.model import load_model
from policy.train import train
from sessions import Session, StateSpec, read_session

CONTROLS = (*CAPTURE_ACTIONS, "pause")
SPEC = StateSpec(("player_x", "player_y", "threat0_dx"), ("aim_x", "aim_y", "hit_time"))


def cheater_recording(path, seed, frames=24, spec=SPEC):
    generator = torch.Generator().manual_seed(seed)
    bindings, schema = recording_schema(CONTROLS)
    with Session(path, "human", schema=schema, state=spec) as run:
        for index in range(frames):
            shade = int(torch.randint(0, 255, (1,), generator=generator))
            values = torch.rand(3, generator=generator).tolist()
            run.append(
                Image.new("RGB", (48, 32), (shade, 40, 90)), index / 12,
                [bindings["move_right"]] if index % 2 else [bindings["fire"]], (values[0], values[1]),
                state=values,
                state_targets=[values[0], values[1], None if index % 3 == 0 else values[2]],
            )
    return path


class CheaterBotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.teaching = cheater_recording(self.root / "cheater-train", 1)
        self.validation = cheater_recording(self.root / "cheater-valid", 2)

    def tearDown(self):
        self.temporary.cleanup()

    def train(self, output, **options):
        with contextlib.redirect_stdout(io.StringIO()):
            train([self.teaching], self.validation, output, epochs=1, width="small", steps_per_epoch=2, **options)
        return output

    def test_recordings_keep_state_under_their_own_integration(self):
        info, rows = read_session(self.teaching)
        self.assertEqual(info["action_schema"]["id"], ID)
        self.assertEqual(info["state"], SPEC.to_dict())
        self.assertEqual(len(rows[0]["state"]), 3)
        self.assertIsNone(rows[0]["state_targets"][2])

    def test_rows_must_match_the_state_spec(self):
        _, schema = recording_schema(CONTROLS)
        with Session(self.root / "bad", "human", schema=schema, state=SPEC) as run:
            with self.assertRaises(ValueError):
                run.append(Image.new("RGB", (48, 32)), 0, [], (.5, .5), state=[1.0])

    def test_training_learns_state_inputs_and_oracle_targets(self):
        for gru_dim in (0, 32):
            with self.subTest(gru_dim=gru_dim):
                output = self.train(self.root / f"cheater-{gru_dim}.pt", gru_dim=gru_dim)
                model = load_model(output)
                self.assertEqual(model.schema.id, ID)
                self.assertEqual(model.state_spec, SPEC)
                self.assertEqual(model.hud_dim, 3)
                self.assertFalse(model.pixels_only)
                checkpoint = torch.load(output, map_location="cpu", weights_only=True)
                self.assertIn("state", checkpoint["training_history"][-1]["validation_loss_parts"])

    def test_live_play_samples_with_state_and_stays_separate(self):
        output = self.train(self.root / "cheater.pt", gru_dim=0)
        policy = CheaterPolicy(output, CONTROLS, SPEC)
        keys, aim, probabilities = policy.sample(Image.new("RGB", (48, 32)), state=[.5, .5, -.2])
        self.assertTrue(set(keys) <= set(CONTROLS))
        self.assertTrue(all(0 <= value <= 1 for value in aim))
        with self.assertRaisesRegex(ValueError, "slime-cheater|Slime checkpoint"):
            LivePolicy(output, CONTROLS)
        with self.assertRaisesRegex(ValueError, "state inputs"):
            CheaterPolicy(output, CONTROLS, StateSpec(("other",), ()))

    def test_cheater_bot_shares_the_slime_upgrade_choice_model(self):
        parent = self.train(self.root / "cheater.pt", gru_dim=0)
        menu = {"phase": "offer", "features": {"c0": .5}, "offers": [
            {"id": "option_a", "available": True, "features": {"f0": 1}},
            {"id": "option_b", "available": True, "features": {"f1": 1}},
        ]}
        outcomes = self.root / "outcomes.jsonl"
        outcomes.write_text("".join(json.dumps({"decision": menu, "chosen_id": chosen, "reward": reward}) + "\n"
                                    for chosen, reward in (("option_a", 1.0), ("option_b", -1.0), (None, 0.0))))
        fitted = self.root / "cheater-choices.pt"
        self.assertEqual(train_choices(outcomes, parent, fitted, epochs=20), 3)
        policy = CheaterPolicy(fitted, CONTROLS, SPEC)
        self.assertIsNotNone(policy.choice_head)
        self.assertIn(policy.sample_choice(menu)["chosen_id"], ("option_a", "option_b", None))
        self.assertEqual(load_model(fitted).schema.id, ID)

    def test_a_state_only_model_never_reads_the_picture(self):
        output = self.train(self.root / "blind.pt", gru_dim=32, state_only=True)
        model = load_model(output)
        self.assertFalse(model.pixels)
        self.assertIsNone(model.vision)
        policy = CheaterPolicy(output, CONTROLS, SPEC)
        state = [.5, .5, -.2]
        torch.manual_seed(3)
        first = policy.sample(Image.new("RGB", (48, 32), (255, 0, 0)), reset=True, state=state)
        torch.manual_seed(3)
        second = policy.sample(Image.new("RGB", (48, 32), (0, 0, 255)), reset=True, state=state)
        self.assertEqual(first, second)
        with self.assertRaisesRegex(ValueError, "state-only"):
            self.train(self.root / "blind-more.pt", gru_dim=32, start=output)

    def test_recordings_with_different_state_versions_align_by_name(self):
        newer = StateSpec(("threat0_dx", "player_x", "new_value"), ("hit_time", "aim_x", "aim_y"))
        later = cheater_recording(self.root / "cheater-newer", 3, spec=newer)
        output = self.root / "mixed.pt"
        with contextlib.redirect_stdout(io.StringIO()):
            train([self.teaching, later], self.validation, output, epochs=1, width="small", steps_per_epoch=2,
                  gru_dim=0)
        model = load_model(output)
        self.assertEqual(model.state_spec.inputs, ("player_x", "player_y", "threat0_dx", "new_value"))
        # The game later drops a value and reorders the rest: play maps them by name.
        policy = CheaterPolicy(output, CONTROLS, StateSpec(("new_value", "threat0_dx", "player_x"), ()))
        self.assertEqual(policy.picks, [2, None, 1, 0])
        keys, aim, _ = policy.sample(Image.new("RGB", (48, 32)), state=[.1, .2, .3])
        self.assertTrue(set(keys) <= set(CONTROLS))
        # Continuing it on recordings of the older layout keeps the checkpoint's layout.
        with contextlib.redirect_stdout(io.StringIO()) as log:
            train([self.teaching], self.validation, output, epochs=1, width="small", steps_per_epoch=2,
                  gru_dim=0, start=output)
        self.assertIn("lack 1 of the state values", log.getvalue())
        self.assertEqual(load_model(output).state_spec.inputs, model.state_spec.inputs)

    def test_state_spec_aligns_rows_by_name(self):
        rows = [{"state": [1.0, 2.0, 3.0], "state_targets": [4.0, None, 6.0]}]
        newer = StateSpec(("threat0_dx", "extra", "player_x"), ("hit_time", "aim_x", "dodge_x"))
        newer.align(rows, SPEC)
        self.assertEqual(rows, [{"state": [3.0, 0.0, 1.0], "state_targets": [6.0, 4.0, None]}])
        self.assertEqual(newer.missing(SPEC), ["extra", "dodge_x"])

    def test_state_spec_needs_announced_inputs(self):
        with self.assertRaises(ValueError):
            state_spec(None)
        self.assertEqual(state_spec(SPEC.to_dict()), SPEC)


if __name__ == "__main__":
    unittest.main()
