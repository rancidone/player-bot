- Cheater-bot is a separate integration with ID `slime-cheater`. Keep its recordings, checkpoints, and runtime separate from `integrations/slime/`. Never let the regular Slime runtime load a cheater-bot checkpoint, or the reverse.
- Share structure with `integrations/slime/` rather than copying it: controls, the live runtime (`CheaterPolicy` subclasses `LivePolicy`), and the upgrade-choice model, which reads only decision metadata and is stored under the `slime` adapter key for both variants.
- The game checkout computes the privileged state and oracle targets and owns their names and meaning. This adapter only validates and forwards the numeric vectors.
- Oracle targets train an auxiliary head. Never use them, or any scripted aim or dodge rule, to choose live inputs. Sample live actions from the model's learned distributions.

## Data format

`session.json` carries `"state": {"inputs": [...], "targets": [...]}` with the names the game announced. Each frame row carries `state`, a list of finite numbers in input order, and optionally `state_targets`, a list in target order where `null` marks a value that is undefined on that frame (for example, an aim point with no enemy on screen). Training reads `state` as a model input and fits `state_targets` with `--state-weight` (default 1). Values are matched by name across recordings, checkpoints, and live play, so never rely on their order.

Player Bot is public. Describe the state in general terms here, in docs, tests, and commit messages; the game checkout documents its own fields.
