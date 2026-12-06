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

Recording format 4 supports optional `observation` objects on frame rows. If an observation has a `layout_id`, it references an entry in the manifest's `layouts` table. Exported clips carry their referenced layouts. Exports also preserve structured decisions in a per-source JSON Lines file under the split's `decisions/` directory.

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

For a new model, choose **Vision resolution** in Studio or pass `--vision-resolution` to the CLI. The default `240x160` and the larger `480x320` input both use a 15 × 10 aim grid. `480x320-fine` keeps a 30 × 20 aim grid. Continuing from a checkpoint uses its saved resolution.

The built-in [lesson adapters](../integrations/lesson.py) show two integrations using the same recording API. The targets lesson uses four movement controls and a select action. The panel lesson uses confirm and cancel with pointer aim. External adapters can own their capture and runtime in a separate checkout. Recordings and checkpoints used in Studio should come from a source you trust.

## Slime adapter

The [Slime adapter](../integrations/slime/) imports recordings into Player Bot’s action schema. It preserves aim, review flags, and optional decision metadata while omitting raw game telemetry, build identifiers, and checkpoint paths. Frames with decision overlays or unmapped inputs stay available for review and are skipped during gameplay imitation training. The game checkout owns capture and in-game replay.

## Recorded state

An integration can also record numeric state with each picture. Declare the names once under `state` in `session.json` as `{"inputs": [...], "targets": [...]}`. Each frame row then carries `state`, a list of finite numbers in input order, and optionally `state_targets`, in target order, with `null` for a value that is undefined on that frame. The model reads `state` together with the picture. An auxiliary head fits `state_targets` with weight `--state-weight`. The head shapes training only and is never used to choose actions. Values are matched by name: a training command combines the names its recordings declare and aligns each recording to them, and live play maps the game's values onto the names a checkpoint keeps. An input a recording or the game lacks reads as 0, and a missing target trains nothing. Recordings with and without a spec can't be mixed. Recordings without a spec train pixel-only models as before. `--state-only` builds a model without vision layers: it reads only `state` and scores the aim grid from memory alone. The [cheater-bot integration](../integrations/slime_cheater/) uses this for privileged Slime state.
