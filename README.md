# Fine-tune a model on your agent's conversations

A sample Recipe whose labelled conversations fine-tune the model its agent runs, on Fireworks,
Tinker or Baseten.

It holds the least a Recipe needs to train, and is the one the Operator's training phase works
from. The agent is a toy prompt router: it reads one prompt and answers with one JSON object saying
whether a small or a big model should serve it. Its conversations, labelled, become the dataset; a
training tunes the agent's own model on your provider account; the tuned model answers in its place.

A second agent, `tone-of-voice`, writes posts in your own tone of voice. It trains on Tinker's Inkling,
SFT then DPO in one training ([Quick start: a tone of voice on Tinker](#quick-start-a-tone-of-voice-on-tinker)).

```
agents/agent.yaml                    the agent: no tools; its ai.model is the model training tunes
prompts/route-a-prompt.md            a starter prompt for chat
judges/routing-answer.yaml           online judge: one valid object whose route follows its own fields
evals/vitest/                        30 held-out prompts, never trained on, scored field by field
training/prompt-router-sft.yaml      SFT spec: datasets, held-out cases, provider, model, one sft stage
training/prompt-router-dpo.yaml      DPO spec: the same agent, one dpo stage on preference pairs
training/router.py                   builds the reply to train on from labels; labels a public dataset for import
training/pairs.py                    builds DPO preference pairs from reviewed replies

agents/tone-of-voice.yaml            a second agent: writes a post in your voice, trained on Tinker
prompts/write-a-post.md              a starter prompt for chat: notes to turn into a post
judges/tone-of-voice-post.yaml       online judge: the reply is the post, with no assistant framing
training/tone-of-voice-sft-dpo.yaml  its spec: an sft stage, then a dpo stage against the base model's replies
training/tone-of-voice.py            turns your own posts into its rows; training/demo/ has 40 to try
evals/harbor/tone-of-voice-*/        12 held-out prompts as Harbor tasks, each reply scored on the author's markers
```

Only `agents/`, `prompts/` and `judges/` deploy; `evals/` and `training/` are read from the
repository (`.recipeignore`). Both agents declare no tools, so the runtime serves each its
own instructions, the system prompt its training rows carry.

## What a Recipe needs to train

- **An agent whose `ai.model` is a model the provider fine-tunes.** The tuned model replaces it.
- **Labelled conversations in the project.** A label is a dataset: import a file, or label the
  agent's replies in the annotations queue.
- **A training spec**, `training/<what it trains>-<its stages>.yaml`: the labels to train on, the
  held-out cases, the provider and base model, and `train.stages`, the methods it runs in order,
  which the name's suffix lists (`-sft`, `-dpo`, `-sft-dpo`). Each stage continues the weights the
  one before it left, so SFT then DPO is one spec and one training, as the tone-of-voice agent's is. One
  agent can have several specs, as this router has; a training names the one it runs.
- **A target script, only when the reply to train on is built from labels.** This router needs one:
  a reviewer marks a wrong reply with the field labels of the right answer (`complexity-3`,
  `needs-math`, `route-big`), and `training/router.py` turns those into the JSON reply. A Recipe whose
  labelled replies are already right trains on them as written and needs no script.

Everything else (rendering with the model's chat template, the provider's trainer, the test loss,
promoting the tuned model) is the platform's.

## Choose a method

| Stages | Spec | Trains on | Starting settings |
| --- | --- | --- | --- |
| **SFT** | [`prompt-router-sft.yaml`](training/prompt-router-sft.yaml) | Labelled replies: the reply to give | `learning_rate: 1e-4` |
| **DPO** | [`prompt-router-dpo.yaml`](training/prompt-router-dpo.yaml) | Preference pairs: a better and a worse reply to the same prompt, compared on the final answer | `learning_rate: 1e-5`, `dpo.beta: 0.1` |
| **SFT, then DPO** | [`tone-of-voice-sft-dpo.yaml`](training/tone-of-voice-sft-dpo.yaml) | SFT on your posts, then DPO from the SFT weights: each post preferred over the base model's reply (`rejected: base`) and over its stiff draft | each stage its own `learning_rate` |
| **GRPO** | not yet | Prompts and a reward judge | |

Start with SFT. DPO suits a model that already answers in the right shape but sometimes picks the
wrong answer: here, a reviewer's correction of a wrong route is a pair, the corrected reply against
the one the model gave ([Train with DPO](#train-with-dpo)).

## Choose a provider

The provider is the agent's `ai.model`. Change it and the spec's `train` block together:

| Provider | `agents/agent.yaml` `ai.model` | spec `train.provider` / `base_model` | Serves the tuned model |
| --- | --- | --- | --- |
| **Fireworks** (default) | `fireworks/accounts/fireworks/models/glm-5p3-flash` | `fireworks` / `accounts/fireworks/models/glm-5p3-flash` | A dedicated deployment, per GPU-hour while it runs |
| **Tinker** | `tinker/thinkingmachines/Inkling-2-Mini:peft:65536:free` | `tinker` / `thinkingmachines/Inkling-2-Mini:peft:65536:free` | Serverless, as soon as training ends |
| **Baseten** | `baseten/zai-org/GLM-5.3-Flash` | `baseten` / `zai-org/GLM-5.3-Flash` | A dedicated deployment, per GPU-hour; also needs a Hugging Face key |

Training is billed by the provider to your account. A dedicated deployment of a large model costs
tens of dollars an hour while a replica runs; the training page's switch disables it, and an
endpoint budget switches it off when reached.

## Quick start with the Operator

The Operator can run the terminal quick start for you. From the console's **Operator** page, or
with `introspection operator training` in a checkout of this repository, ask it:

```text
Read this Recipe's README and follow its "Quick start from the terminal" to fine-tune the agent.
If the project already has the router-seed label, train on that instead of importing again. Check a sample of the data with me, run a 5-step trial training and report its
loss step by step, and ask me before running the full training or deploying anything.
```

It asks which provider and model to train, proposing the agent's own (Fireworks, from its
`ai.model`; [Choose a provider](#choose-a-provider) lists the others), and works through its
training phase's steps with you:

1. **Connect**: asks which provider, then which of its models to tune (from `introspection models
   list --type training`), and checks the project holds the provider's key, or sends you to add one.
2. **Prepare**: finds the labels holding examples, or imports a file (`training/router.py` makes one
   from Fireworks' prompt-router dataset), and checks no held-out case is among them.
3. **Spec**: checks `training/prompt-router-sft.yaml` against the labels and the agent's model. A trial
   on another label or model needs no change to it: the run takes them as flags.
4. **Run**: a short trial, then the full run. It opens the run's page and reports each step's loss
   as it lands.
5. **Serve**: shows the hardware and its hourly price, and asks about a budget, before deploying the
   tuned model; then lets you chat with it, and compares it with the base model on the held-out
   cases.

For a Recipe of your own, the Operator writes the spec (and a target script, when the labels build
the reply) in the same shape as the files here.

## Quick start from the terminal

It needs `introspection` 0.110 or later and a key for the provider (Fireworks below).

**Publish the Recipe** in the project you log in to, and **give the project the key**. It's stored
write-only, and one key trains and serves:

```bash
introspection login
introspection runtimes create --yes                   # prompt-router, from this checkout
introspection bindings credentials create --name FIREWORKS_API_KEY --from-env FIREWORKS_API_KEY
introspection bindings endpoints create --kind llm --name fireworks \
  --provider fireworks --credential FIREWORKS_API_KEY
```

**Import a labelled dataset.** `training/router.py` downloads Fireworks' 600-row prompt-router dataset and
labels each answer as a person checking it would: `router-correct` and its field labels. It leaves
out the held-out cases' prompts, so the comparison scores prompts the training never saw. The import
loads each row as a conversation with those labels; `--label router-seed` marks the whole import.

```bash
python3 training/router.py                            # writes train.labelled.jsonl
introspection conversations import train.labelled.jsonl \
  -r prompt-router -e staging --label router-seed --wait
```

**Train on the label**, a few steps first. The training takes the base model from the spec and the
project's key, and its page draws the train and test loss as it goes:

```bash
TRAINING=$(introspection training start -r prompt-router -e staging \
  --label router-seed --max-steps 5 --query task.id -o table)
introspection open --training $TRAINING
introspection training logs $TRAINING -f               # each step's loss, until it ends
```

Without `--max-steps` it trains for the spec's steps, or one pass over the examples.

**Serve and chat with it.** On Tinker the tuned model answers at once. On Fireworks or Baseten it
needs a dedicated deployment, billed per GPU-hour while a replica runs: list the hardware the
provider matches to the tuned model, with its price, then deploy on one (or use the training page's
switch, whose dialog lists the same). GLM 5.3 Flash deploys on 4x B300 on Fireworks, about $60 an
hour.

```bash
introspection training serve $TRAINING --list-hardware
introspection training serve $TRAINING --hardware <shape or GPU type> --min-replicas 0 --max-replicas 1
introspection tasks create -r prompt-router -e staging --model $TRAINING \
  --prompt "Write a Java method that checks whether a year is a leap year."
introspection training serve $TRAINING --disable                 # stops billing; keeps it
```

On a project you own, `--budget <usd> --budget-period day|week|month` with the deploy caps what the
endpoint can spend; reaching it switches the endpoint off. The training page's Spend card sets the
same.

Until the tuned model answers, the base model does, so the chat runs either way. The run's page
shows what the provider billed for training and serving under **Spend**.

## Quick start: a tone of voice on Tinker

The `tone-of-voice` agent on Tinker's free `Inkling-2-Mini`, trained on the 40 made-up demo posts in
`training/demo/`; [Train a tone of voice](#train-a-tone-of-voice) swaps in your own. Tinker serves
the tuned model as soon as training ends, so there is nothing to deploy.

```bash
introspection login
introspection runtimes create --yes
introspection bindings credentials create --name TINKER_API_KEY --from-env TINKER_API_KEY
introspection bindings endpoints create --kind llm --name tinker \
  --provider tinker --credential TINKER_API_KEY

python3 training/tone-of-voice.py prepare training/demo --chunks training/demo/chunks.jsonl

TRAINING=$(introspection training start -r prompt-router -e staging --agent tone-of-voice \
  --prompt @data/tone-of-voice/tone-of-voice.labelled.jsonl --query task.id -o table --metadata '{"training": {
    "lora_rank": 32, "max_seq_len": 4096,
    "stages": [{"method": "sft", "epochs": 8, "learning_rate": 1e-4},
               {"method": "dpo", "epochs": 2, "learning_rate": 3e-5, "dpo_beta": 0.1,
                "rejected": "base"}]}}')
introspection training logs $TRAINING -f
introspection tasks create -r prompt-router -e staging --agent tone-of-voice --model $TRAINING \
  --prompt "notes: 3 flats this week. all the same tyre. cheap tubes, not bad luck."
```

The tone-of-voice agent declares no tools, so the runtime serves it its own instructions, the system
prompt the rows above carry. Give it tools and the runtime adds its workspace and session blocks:
then prepare the rows with the prompt a served reply recorded (`--system-file`).

The stages are [`training/tone-of-voice-sft-dpo.yaml`](training/tone-of-voice-sft-dpo.yaml)'s, passed in `--metadata` until a
training reads them from the spec. The tuned model answers all lowercase, a number in its first
line and a closing `rule:`, which the base model never does.

## Train with DPO

A DPO training compares two replies to the same prompt and moves the model toward the better one.
Its examples are pairs, which `training/pairs.py` builds:

```bash
# From reviewed replies: each one a reviewer marked wrong, with the field labels of the right answer.
introspection annotations export --label router-wrong --label router-corrected \
  --output-file reviewed.jsonl
python3 training/pairs.py reviewed.jsonl --out pairs.jsonl

# Or, to try the pipeline before anyone has reviewed a reply: synthetic pairs from the import file,
# each correct answer against itself with the route flipped. They teach the route rule only.
python3 training/pairs.py train.labelled.jsonl --synthetic --out pairs.jsonl
```

`introspection training start` does not read the spec's stages yet, so a DPO training is created
through the tasks API: attach `pairs.jsonl`, name it as the prompt, and set the stages in
`metadata.training`, with the project's Fireworks key as its endpoint:

```json
{
  "kind": "training",
  "runtime": "prompt-router",
  "prompt": "@/workspace/files/pairs.jsonl",
  "files": [{"id": "<the uploaded file's id>", "name": "pairs.jsonl"}],
  "metadata": {
    "training": {
      "stages": [{"method": "dpo", "dpo_beta": 0.1}],
      "provider_endpoint_id": "<the fireworks endpoint's id>",
      "base_model": "accounts/fireworks/models/glm-5p3-flash",
      "max_steps": 5
    }
  }
}
```

Its page draws the loss and, beside it, the share of held-out pairs the model prefers the right
way, which starts at 0 and should rise.

## What the platform reads today

| Spec key | Read |
| --- | --- |
| `train.provider`, `train.base_model`, `train.max_steps` | Yes, by `introspection training start` |
| `select.include` / `exclude` | Not yet: pass the labels with `--label` |
| `select.holdout` | Not yet: the run holds out `validation_fraction` of its rows for the test loss |
| `target.script` | Not yet: the run trains on the labelled replies as written |
| `train.stages`, `lora_rank`, `max_seq_len` | Not yet: a training runs one `sft` stage unless it names its own in `metadata.training` ([Train with DPO](#train-with-dpo)) |

## Train a tone of voice

The `tone-of-voice` agent writes posts the way you do. Its examples are your own posts as the replies, each
with a prompt written for it: rough notes, a topic brief or a stiff draft, the three ways someone
asks for a post. It trains on Tinker, whose tuned model answers as soon as training ends, starting
on the free `Inkling-2-Mini` tier.

**Your writing.** Markdown or text files, one post each, and a LinkedIn export (Settings, Data
privacy, Get a copy of your data: `Shares.csv` and `Articles/`). Put them under `writing/`, which
is ignored. Thirty posts or more make a voice; short posts alone make a thin one, so add longer
writing if you have it.

**Prepare, write the prompts, prepare again.** `prepare` splits long posts at paragraphs, holds out
whole posts for the comparison, and writes the training rows for every chunk that has a prompt. A
prompt is written from its chunk without reusing its phrasing, as the chunk's `instruction` says, so
the model learns to supply the voice rather than copy the prompt. The Operator writes them with you;
any model you trust with your writing will do. Run `prepare` again whenever prompts are written or
writing is added: chunks keep their prompts, and it says how many still need one.

```bash
python3 training/tone-of-voice.py prepare writing/       # data/tone-of-voice/chunks.jsonl, the rows and held-out cases
# write each chunk's "prompt" in data/tone-of-voice/chunks.jsonl
python3 training/tone-of-voice.py prepare writing/       # again, until no chunk needs a prompt
```

**To try it first**, `training/demo/` holds 40 posts by a made-up bike-shop owner, in a voice the
base model does not write in (all lowercase, a number in the first line, a closing `rule:`), with
their prompts already written in `training/demo/chunks.jsonl`:

```bash
python3 training/tone-of-voice.py prepare training/demo --chunks training/demo/chunks.jsonl
```

**Pairs.** The DPO stage prefers each post over the base model's own reply to its prompt, which
the training samples before it starts (`rejected: base`): what the model writes by default is what
it learns to move away from. For each chunk whose prompt is a stiff draft, `prepare` also writes a
pair of the post over the draft itself.

**Train and chat** as in the [quick start](#quick-start-a-tone-of-voice-on-tinker), on your own
rows. The rows file trains as it is; importing it as well
(`introspection conversations import data/tone-of-voice/tone-of-voice.labelled.jsonl --label tone-of-voice-seed`) makes it a
dataset you can review, but import it once, since each import adds its rows again.

Give it a held-out case's prompt from `data/tone-of-voice/held-out.jsonl` and compare its reply with that
post (`expected.post`) and with the base model's. A reply that repeats long runs of a training post
has memorised rather than learnt the voice: fewer epochs or a lower learning rate.

Keep the agent free of tools, skills and subagents: the runtime then serves it exactly the
instructions its rows carry. With any of them it adds workspace and session blocks the rows lack,
so pass the prompt a served conversation recorded as `prepare --system-file`.

**With the Operator**, from a checkout of this repository:

```text
Read this Recipe's README, "Train a tone of voice". My writing is under writing/. Run prepare, then
write each chunk's prompt following its instruction, and show me ten before writing the rest. Run
prepare again, run a 5-step trial and report its loss, then ask me before the full training.
```

## Check the agent

```bash
introspection check
introspection local -p "Prove that sqrt(2) is irrational"
introspection eval approve route-small-01      # each case needs the owner's approval once
introspection eval run --runner vitest
```

Each reply must be exactly one JSON object. The route must follow its own fields: `"small model"`
only when `complexity` is 1 or 2 and both `math` and `code` are false, as
`judges/routing-answer.yaml` checks. Each held-out case scores a valid object and each of the five
fields, and passes only when all six score 1.

The tone-of-voice agent's suite is the Harbor tasks, one per held-out prompt. `--agent` applies to
every suite a run takes, so run each runner with its own agent:

```bash
introspection eval run --runner harbor --agent tone-of-voice
```

Each reply scores the share of the demo author's markers it has (lowercase, a number in the first
line, short paragraphs, 40 to 350 words, a closing `rule:` line), and 0 when it frames the post. Run
it before and after a training and compare the two runs with `introspection eval compare`.
