# Architecture and recording format

`player.py` is the CLI. `sessions.py` reads and writes recordings, and `clean_data.py` prepares contiguous spans of usable examples. `policy/` contains the model, training loop, and validation and test scoring. `replay.py` draws recorded and predicted actions over source frames and sends the result to FFmpeg.

Studio runs on the local loopback interface. The Python server starts the same training command as the CLI, stores job state in SQLite, and streams progress and structured metrics to the browser. The Reviewer writes edits and bookmarks to the recording directory. Store source recordings separately if you need to preserve their original labels.

## Connect a recording source

An adapter owns capture, input mapping, and any integration needed to operate the target application. To use its data in the workbench, write one directory per recording directly under `runs/`. Keep capture at 12 samples per second and use a consistent viewport size within each recording.

A recording has JPEG frames, a `session.json` manifest, and a `samples.jsonl` stream. Declare a schema once in the adapter and attach it to each recording. The action list determines the checkpoint's output order. The optional movement tuple identifies up, left, down, and right in that order, independently of where those actions appear in the list. Other actions are independent buttons. Optional `progress_events` identify events that `--progress-weight` can use for extra sampling.

```python
from action_schema import ActionSchema
from sessions import Session

schema = ActionSchema(
    "platformer",
    actions=("jump", "go_right", "go_left"),
)

with Session("runs/demo-recording", "human", schema=schema) as recording:
    # Repeat for each captured PIL image and sampled input.
    recording.append(frame, timestamp_seconds, ["go_right"], (0.5, 0.5))
```

For a platformer with independent left and right controls, leave `movement` empty. Declare all four movement actions for a game that uses Player Bot's nine-way movement head, which combines the horizontal and vertical directions. Use a stable integration ID and keep the schema consistent across recordings. For an intentional control change, use a new schema and train a new checkpoint.

An adapter in another language can write the same JSON directly. Place the schema under `action_schema` in `session.json`. Its fields are `id`, `actions`, `movement`, and `progress_events`. The last two may be omitted. If the manifest also supplies `controls`, it must equal `actions` in the same order. Earlier Player Bot recordings and checkpoints without a schema use the original target lesson's controls.

Timestamps are elapsed seconds in increasing order. Aim is in viewport coordinates from zero to one with the origin at the top left. For an integration without a pointer, write `[0.5, 0.5]` and use `--aim-weight 0` to exclude aim from the training objective and checkpoint selection. Human recordings log the input active at capture time. Training pairs a picture with the next human sample’s input. Generated lessons and direct edits carry their own frame’s response. Cleaning puts corrected spans in separate clips so a correction can train on its own image without supplying a label to the preceding recorded frame. Optional logged events can help find spans to review. A bookmark marked for practice is eligible for extra sampling. Analysis bookmarks support inspection and validation breakdowns.

## Train and inspect

Create three independent recordings with the same schema, then select their roles in Studio or run the equivalent command from the checkout. A starting checkpoint or a model used to render replay predictions must match that schema.

```sh
uv run --locked player.py train runs/demo-train \
  --valid runs/demo-validation --test runs/demo-test \
  --out models/demo-policy.pt --epochs 8
uv run --locked player.py replay runs/demo-test \
  --model models/demo-policy.pt --out demo-comparison.mp4
```

Use `--synthetic-demo` for generated lesson recordings. Key F1 measures agreement with the demonstration on pressed actions. Movement F1 covers the directional group when it exists, and aim error measures distance between predicted and demonstrated aim in viewport units. These are offline metrics measured on recorded frames. A live integration would also need to evaluate whether its own actions lead it into states it was trained to handle.

The built-in [lesson adapters](../integrations/lesson.py) show two integrations using the same recording API. The targets lesson uses four movement controls and a select action. The panel lesson uses confirm and cancel with pointer aim. External adapters can own their capture and runtime in a separate checkout. Recordings and checkpoints used in Studio should come from a source you trust.

## Slime adapter

The [Slime adapter](../integrations/slime.py) imports 12 FPS viewport captures from disk. It maps movement and three gameplay buttons into a dedicated schema and retains aim and review flags. It marks frames with unmapped controls as skipped so those actions do not become idle labels. Imported manifests and rows omit game state, build identifiers, and checkpoint paths. The game produces the capture and handles in-game replay.
