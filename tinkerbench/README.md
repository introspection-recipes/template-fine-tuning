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

## Reproduce the first run

You need Docker, [Harbor](https://github.com/laude-institute/harbor) (0.24 or later), Pi signed in to an OpenAI
subscription (`pi` then `/login`, OpenAI Codex), and a Tinker API key with about $6 of credit.

```bash
cd tinkerbench
(umask 077; printf 'TINKER_API_KEY=' > ~/.config/tinker.env)
stty -echo; head -n 1 >> ~/.config/tinker.env; stty echo   # paste the key, then Enter
python3 build.py contract-clauses --budget 5 --minutes 60
ENV_FILE=~/.config/tinker.env ./run.sh first stages
```

`build.py` fetches the task at the pinned TinkerBench revision and bakes introspection-transform 0.9.0 into its image.
`run.sh` starts one Harbor trial: the `stages` agent on `openai-codex/gpt-6.2-sol` with high thinking, a $5 Tinker
budget, and grading capped at $10. Pass a fourth argument for another Pi model, or `pi` instead of `stages` for plain
Pi on the same model, the baseline to compare with. The result is in `runs/first/stages/contract-clauses/*/verifier/`:
`score.json` holds the reward, and the agent's own report ends `agent/pi.txt`.

What the first run got (2026-12-20). An agent's choices differ from run to run, so expect a spread, not these numbers:

| | |
| --- | --- |
| Base model | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, thinking off |
| Dev F1, 372 items | base 0.405, after SFT 0.542, after DPO 0.485, so SFT was submitted |
| Held-out F1 | 0.519 |
| Reward | 0.025 |
| Tinker spend | $4.17 training and scoring, $0.57 grading |

DPO against the base model's replies lowered dev F1 here: on an extraction task the base often answers in part right,
so its reply is a poor rejected side.

TinkerBench's tasks and every run stay out of git (`evals/`, `runs/`): its data must never enter a repository or a
training corpus, and runs are never uploaded.
