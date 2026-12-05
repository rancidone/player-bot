# Player Bot

Player Bot is a local workbench for learning controls from screen frames and demonstrations. It pairs a PyTorch imitation policy with a browser Studio for reviewing examples, inspecting training, and comparing held-out results.

![Slime viewport capture with the recorded actions overlaid](docs/media/slime-capture.gif)

A short Slime recording imported through the included adapter. The overlay shows the human player's recorded actions.

The built-in lesson uses synthetic frames and labels for movement toward a colored disk, aim at its center, and selection of pink targets. Separate seeded recordings let you inspect what the policy learned and replay its predictions alongside the demonstrated inputs.

## Run the lesson

Install [uv](https://docs.astral.sh/uv/) and FFmpeg, then run these commands from the checkout. uv installs the locked Python dependencies.

```sh
uv run --locked player.py lesson
uv run --locked player.py ui
```

Open `runs/first-lesson/compare.mp4` to see the policy and teacher actions overlaid on the same held-out frames. Open the `first-lesson` run in Studio’s **Reviewer** to step through the source frames. **Analytics** shows the training curve and **Live** shows the full job output and test scores.

The lesson saves the checkpoint beside the video. The `first-lesson-train` and `first-lesson-validation` recordings are siblings of the test run. Supply `lesson --out runs/another-lesson` to generate another copy.

## Design

- **Time-aligned inputs.** The data loader accounts for when an input was sampled relative to its frame. A Studio correction supplies the response for its own frame and breaks next-frame alignment at that boundary.
- **Whole-run evaluation.** Validation chooses the checkpoint. Test recordings are scored once after selection. The trainer checks recording lineage across splits, including clips derived from the same source.
- **Inspectability.** Reviewers can correct actions, exclude frames, and bookmark examples. Training records save the data split and parent checkpoint so a later run can be compared against the same test set.

Each integration declares its own buttons and, if it uses directional movement, the four actions that represent it. Recordings and checkpoints store the schema. Player Bot keeps train, validation, and test runs on one schema, while Studio can review runs from several integrations in the same workspace.

Try a second schema with two buttons and pointer aim:

```sh
uv run --locked player.py lesson --integration panel --out runs/panel-lesson
```

Both lessons measure imitation on generated frames.

## Import a Slime recording

Given a local viewport capture with `session.json`, `samples.jsonl`, and JPEG frames, run:

```sh
uv run --locked player.py import-slime /path/to/capture --out runs/slime-run
```

Open `slime-run` in Studio to review the recorded movement, aim, and action labels. The game checkout owns capture and in-game replay.

Use `import-slime --capture-controls` to train on the capture’s full action vocabulary. Studio’s **Play** view supports recording, live play, and benchmarking when the local Slime runner is available. The runner is discovered in a sibling `slime-player` checkout. Set `PLAYER_BOT_SLIME_RUNNER` to use another location. Run `player.py record --help` or `player.py play --help` for CLI options.

See [the architecture and recording format](docs/architecture.md) for the data boundary and a custom training command. The Player Bot source is [MIT licensed](LICENSE). The Slime preview is included for viewing. Local recordings, checkpoints, videos, job logs, and reports are ignored by Git.

## Verification

```sh
uv run --locked python -m unittest discover -s tests -t . -v
```

CI also runs the standalone lesson and decodes the exported video with FFmpeg.
