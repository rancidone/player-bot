import unittest
from unittest.mock import patch

import torch

from policy.config import SIZE
from policy.model import Player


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
