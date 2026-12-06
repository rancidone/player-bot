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

Use `import-slime --capture-controls` to preserve the full set of inputs as generic button IDs. Studio’s **Play** view uses the trainer tools in the Slime game checkout for recording, live play, and benchmarking. Player Bot looks for a sibling `slimepocalypse` checkout by default. Set `PLAYER_BOT_SLIME_GAME` or pass `--game` to a live CLI command to use another checkout.

## Cheater-bot

Cheater-bot is a separate Slime player that trains with privileged game state. Its recordings and checkpoints use the `slime-cheater` integration ID, so the regular Slime player can't load them, and the cheater runtime can't load regular checkpoints. Add `--integration slime-cheater` to a live command:

```sh
uv run --locked player.py record --integration slime-cheater
uv run --locked player.py train runs/cheater-record-a --valid runs/cheater-record-b \
  --out models/cheater-bot/cheater.pt
uv run --locked player.py play --integration slime-cheater --model models/cheater-bot/cheater.pt
```

The same flag works with `capture`, `branch`, and `resimulate`. With it, a source run of the game logs privileged state beside each picture: exact positions, velocities, and timers for the player, enemies, and every incoming threat, and everything else the picture shows. The game simulates each threat forward with its own rules, against the player standing still and moving each way. It also logs oracle answers, such as the intercept aim point, the time until the next hit for each movement direction, and which way clears it. The model reads the state with the picture. The oracle answers train an auxiliary head (`--state-weight`, default 1) and are never used to pick inputs. Live actions are sampled from the model, as for the regular player. Exported game builds exclude the hook.

Train with `--state-only` for a model that reads only the state and never looks at the picture. It samples aim from the same grid as a vision model. State values are matched by name, so recordings from different game versions train together, and a game that adds, drops, or reorders values can still play an older checkpoint. A value a recording or the game lacks reads as 0. Both players share the Slime controls, live runtime, and upgrade-choice model, so `train-choices` and `sample-choice` accept either kind of checkpoint.

See [the architecture and recording format](docs/architecture.md) for the data boundary and a custom training command. The Player Bot source is [MIT licensed](LICENSE). The Slime preview is included for viewing. Local recordings, checkpoints, videos, job logs, and reports are ignored by Git.

## Verification

```sh
uv run --locked python -m unittest discover -s tests -t . -v
```

CI also runs the standalone lesson and decodes the exported video with FFmpeg.
