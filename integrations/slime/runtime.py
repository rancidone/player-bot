"""Serve sampled actions to a local Slime runner over standard input and output."""

import base64
import io
import json
import sys

from PIL import Image

from policy.model import PolicyState, load_model

from . import CAPTURE_ACTIONS, SCHEMA
from .whims import choice_head, sample_whim


def serve(checkpoint, threshold):
    model = load_model(checkpoint)
    if model.schema.id != SCHEMA.id:
        raise ValueError("Live Slime play needs a Slime checkpoint.")
    if not 0 <= threshold <= 1:
        raise ValueError("Model threshold must be between zero and one.")
    control_names = ({label: key for key, label in CAPTURE_ACTIONS.items()} if model.schema == SCHEMA
                     else {key: key for key in model.schema.actions})
    state = PolicyState(model)
    head = choice_head(model.adapter_data)
    print(json.dumps({"controls": list(control_names.values()), "ratio": model.ratio,
                      "choice_model": head is not None}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if "menu" in request:
            decision = sample_whim(head, request["menu"])
        else:
            if request.get("reset"):
                state.reset_memory()
            with Image.open(io.BytesIO(base64.b64decode(request["jpeg"])), formats=["JPEG"]) as frame:
                keys, aim, probabilities = state.sample(frame, threshold=threshold)
            decision = {"keys": [control_names[key] for key in keys], "aim": aim,
                        "p": {control_names[key]: p for key, p in probabilities.items()}}
        print(json.dumps(decision), flush=True)


if __name__ == "__main__":
    try:
        serve(sys.argv[1], float(sys.argv[2]))
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
