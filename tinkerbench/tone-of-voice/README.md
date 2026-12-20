# TinkerBench: tone of voice

A [TinkerBench](https://github.com/thinking-machines-lab/tinkerbench)-style task for this Recipe's
`tone-of-voice` agent: fine-tune Inkling-2-Mini on Tinker, through the platform, to write posts in the demo
author's voice, then grade the checkpoint on prompts it never saw.

- `instruction.md`: the task, as an agent is given it.
- `tests/hidden.jsonl`: 12 hidden prompts with reference posts, on topics no training post covers.
- `tests/grade.py`: samples the checkpoint `model.json` names, and the untrained base, on each hidden
  prompt with the system prompt the runtime serves, and scores quality and cost.
- `run.sh <runtime> [environment] [stages]`: reads the system prompt the runtime serves the tone-of-voice
  agent from one reply, prepares the rows with it, trains through the platform, writes `model.json`
  and grades it, under `runs/`.

The model is trained and graded on the prompt chat sends it. For this tool-less agent that is its
own instructions and Pi's one-line `<cwd>` section; the runs below were made when the runtime also
added its workspace, session and date blocks.

```bash
./tinkerbench/tone-of-voice/run.sh tone-of-voice-trial staging
```

**Quality** is the mean over the hidden prompts of the share of the voice's markers a reply has
(all lowercase, a number in its first line, short paragraphs, a closing `rule:` line, 40 to 350
words), and 0 for a reply that does not finish, frames itself as an assistant, or shares a run of
12 words with a training post. **Cost** is the tokens read and written at Inkling-2-Mini's list
price. The **reward** is the quality gained over the untrained base, as a share of what was left to
gain, scaled down when a finished reply costs more than the base's. TinkerBench measures the area a
model adds to the untrained models' quality-cost frontier; with one base model, this is that
frontier's single point.

## Results

Inkling-2-Mini free tier, rank 32, the served prompt, sampled at temperature 1 as chat serves it.
Configurations were compared on `tests/dev.jsonl` (30 prompts, 2 replies each); the hidden set
graded the chosen one once, 3 replies a prompt.

Hidden set, 36 replies:

| Model | Quality | USD per pass | Reward | Finished | Lowercase | Ends `rule:` |
| --- | --- | --- | --- | --- | --- | --- |
| Untrained base | 0.01 | 0.0068 | | | | |
| SFT 8 epochs | 0.86 | 0.0047 | 0.85 | 35 | 36 | 32 |
| SFT 8 epochs → DPO, `tone-of-voice-sft-dpo` | 0.83 | 0.0046 | 0.83 | 35 | 36 | 28 |

Dev set, 60 replies, in the order tried; DPO is against the base model's replies unless noted:

| Model | SFT alone | With its DPO stage |
| --- | --- | --- |
| SFT 4 epochs, DPO 1 epoch at 1.5e-5, beta 0.07 | 0.46 | 0.58 |
| SFT 4 epochs, DPO against the policy's replies | 0.51 | 0.53 |
| SFT 4 epochs at 2e-4, DPO as the first row | 0.82 | 0.80 |
| SFT 8 epochs, DPO as the first row | 0.88 | 0.88 |
| SFT 12 epochs, DPO as the first row | 0.89 | 0.85 |
| SFT 8 epochs, DPO 2 epochs at 3e-5, beta 0.1 | 0.87 | 0.90 |

- **SFT carries the voice.** Eight epochs over 36 posts takes it from 0.5 to about 0.88, every
  reply finishing, though the held-out loss turns after three. Twelve add nothing.
- **DPO against base replies helps a weak SFT model** (+0.12) and moves a strong one by less than
  the noise, about 0.03 at these sizes. `rejected: policy`, pairing against the tuned model's own
  replies, did no better than base replies.
- **The untrained base never wrote the post** while the runtime served it the workspace block: it
  called a tool to list its files. The runtime now serves a tool-less agent its instructions alone.
  Trained on those, the tuned stages score 0.88 on dev, and 0.89 with Pi's `<cwd>` line added: the
  line does not matter, and rows from `tone-of-voice.py prepare` need no `--system-file`.
- **Greedy decoding misleads.** Sampled at temperature 0, half the tuned replies loop on `rule:`
  lines to the token limit; at the served temperature almost none do.
