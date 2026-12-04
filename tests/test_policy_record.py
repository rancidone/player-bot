import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from clean_data import human_clips
from sessions import KEYS, Session, policy_action, policy_record, read_session, targets


def picture():
    return Image.new("RGB", (48, 32), (20, 22, 37))


class PolicyRecordTests(unittest.TestCase):
    def test_coached_row_keeps_the_models_own_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            with Session(path, "policy") as run:
                run.append(picture(), 0.0, ["move_left"], (0.25, 0.5), teacher=True,
                           policy=policy_record(["move_right", "select"], (0.712345678, 0.4),
                                                {"select": 0.91234, "move_up": 0.004}))
                run.append(picture(), 0.1, ["select"], (0.7, 0.4), teacher=False,
                           policy=policy_record(["select"], (0.7, 0.4), {"select": 0.8}))
            _, rows = read_session(path)
            self.assertEqual(rows[0]["policy"], {"keys": ["move_right", "select"], "aim": [0.71235, 0.4],
                                                 "p": {"select": 0.912}})
            self.assertEqual(policy_action(rows[0]), (["move_right", "select"], [0.71235, 0.4], {"select": 0.912}))
            # What was pressed, and so what training learns, is unchanged.
            self.assertEqual(rows[0]["keys"], ["move_left"])
            self.assertEqual(targets({"source": "policy"}, rows), [None, (["select"], [0.7, 0.4])])
            line = (path / "samples.jsonl").read_text().splitlines()[0]
            self.assertEqual(json.loads(line)["policy"]["keys"], ["move_right", "select"])

    def test_no_probabilities_leaves_out_p(self):
        self.assertEqual(policy_record([], (0.5, 0.5)), {"keys": [], "aim": [0.5, 0.5]})

    def test_older_rows_without_the_field_still_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old"
            with Session(path, "policy") as run:
                run.append(picture(), 0.0, ["move_up"], (0.5, 0.5), teacher=True)
                run.append(picture(), 0.1, ["move_up"], (0.5, 0.5), teacher=True)
            _, rows = read_session(path)
            self.assertNotIn("policy", rows[0])
            self.assertIsNone(policy_action(rows[0]))
            self.assertIsNone(policy_action({"keys": [], "aim": [0, 0], "policy": {"p": {}}}))

    def test_cleaned_clips_drop_the_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "takeover"
            with Session(path, "policy") as run:
                for i in range(3):
                    run.append(picture(), i / 12, ["select"], (0.5, 0.5), teacher=True,
                               policy=policy_record(["move_up"], (0.1, 0.1)))
            (_, (_, rows, _)), = list(human_clips(path))
            self.assertTrue(all("policy" not in row for row in rows))


class ProposalTests(unittest.TestCase):
    def test_model_keeps_proposing_while_a_human_coaches(self):
        import torch

        from policy.model import PolicyState
        from policy.model import Player

        torch.manual_seed(0)
        model = Player(width="small", gru_dim=8).eval()
        state = PolicyState(model)
        self.assertIsNone(state.proposal())
        state.observe_human(picture(), ["select"], [0.5, 0.5])
        first_hidden = state.hidden
        keys, aim, probs = state.proposal()
        self.assertIsNotNone(first_hidden)
        self.assertTrue(set(keys) <= set(KEYS))
        self.assertEqual(len(aim), 2)
        self.assertNotIn("move_up", probs)
        self.assertIn("select", probs)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs.values()))
        # Select is in the proposal exactly when its probability clears the threshold.
        self.assertEqual("select" in state.proposal(0.5)[0], probs["select"] > 0.5)
        played = state.step(picture())
        self.assertIsNot(state.hidden, first_hidden)
        self.assertEqual(state.proposal()[:2], played)
        record = policy_record(*state.proposal())
        self.assertEqual(policy_action({"policy": record})[0], sorted(played[0]))


if __name__ == "__main__":
    unittest.main()
