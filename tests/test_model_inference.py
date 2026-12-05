import unittest
from unittest.mock import patch

import torch
from PIL import Image

from policy.config import SIZE
from policy.model import Player, PolicyState


class ModelInferenceTest(unittest.TestCase):
    def test_forward_keeps_actions_without_evaluating_the_legacy_seeing_head(self):
        model = Player(hud_dim=0, memory=(0,), gru_dim=0).eval()
        frames = torch.zeros(1, 3, SIZE[1], SIZE[0])
        with torch.inference_mode():
            full = model._run(frames)
            with patch.object(model.sees, "forward", side_effect=AssertionError("seeing head used")):
                keys, aim = model(frames)

        self.assertIn("see_logits", full)
        torch.testing.assert_close(keys, full["keys"])
        torch.testing.assert_close(aim, full["aim"])

    def test_live_actions_sample_movement_buttons_and_aim(self):
        model = Player(memory=(0,), width="small", gru_dim=0).eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        policy = PolicyState(model)
        rng = torch.Generator().manual_seed(19)
        frame = Image.new("RGB", (48, 32))
        draws = [policy.sample(frame, generator=rng) for _ in range(12)]
        self.assertEqual({"select" in keys for keys, _, _ in draws}, {True, False})
        self.assertGreater(len({tuple(key for key in keys if key != "select") for keys, _, _ in draws}), 1)
        self.assertGreater(len({tuple(aim) for _, aim, _ in draws}), 1)
        for keys, aim, probabilities in draws:
            self.assertFalse({"move_up", "move_down"}.issubset(keys))
            self.assertFalse({"move_left", "move_right"}.issubset(keys))
            self.assertTrue(all(0 <= coordinate <= 1 for coordinate in aim))
            self.assertEqual(probabilities, {"select": 0.5})
