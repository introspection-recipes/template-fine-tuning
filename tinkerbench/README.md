# TinkerBench

This template's training method on a [TinkerBench](https://github.com/thinking-machines-lab/tinkerbench) task: an agent
turns the task's data into `introspection.training/v1` rows, writes a staged spec, and trains SFT then DPO against the
base model's own replies (`rejected: base`) on Tinker with
[introspection-transform](https://pypi.org/project/introspection-transform/)'s `train_stages`. It is compared with plain
Pi on the same task.

| File | What it is |
| --- | --- |
| `build.py` | Fetches a task at a pinned TinkerBench revision into `evals/`, bakes introspection-transform into its image, and can lower its budget and time |
| `train.py` | Trains a spec's stages, rendered with the renderer the task evaluates with; `--render-only` checks the rows for free |
| `agents/stages.yaml` | The Recipe agent: the method, step by step |
| `harbor/recipe_pi.py` | Harbor's Pi agent on this machine's Pi subscription, alone or running the Recipe agent |
| `run.sh` | One Harbor trial |

## Run

```bash
python3 build.py contract-clauses --budget 5 --minutes 60
ENV_FILE=~/.config/tinker.env ./run.sh first stages     # or: ./run.sh first pi
```

`ENV_FILE` is a file only you can read (`chmod 600`) holding `TINKER_API_KEY`. The agent runs on the OpenAI
subscription Pi is signed in to (`openai-codex/gpt-6.2-sol`); pass a fourth argument for another Pi model. Each trial
spends up to `--budget` on training, and grading spends about as much again.

TinkerBench's tasks and every run stay out of git (`evals/`, `runs/`): its data must never enter a repository or a
training corpus, and runs are never uploaded.
