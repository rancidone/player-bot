Combat must never be scripted.

- Sample new model-controlled gameplay decisions from the model's learned action distribution. Do not use deterministic argmax, hand-tuned rankings, or scripted actions to make those decisions. Deterministic replay is for playing back recorded inputs.
- Keep shared modeling, training, recording, evaluation, CLI, and Studio code game-neutral. Put game-specific observations, actions, model heads, rewards, and training workflows in the corresponding integration.
- Each game checkout owns its rules, UI, and hooks that expose observations and apply inputs. The Player Bot integration consumes those observations and samples model decisions.
