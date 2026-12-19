# Voice benchmark

A [TinkerBench](https://github.com/thinking-machines-lab/tinkerbench)-style task for this Recipe's
`voice` agent: fine-tune Inkling-2-Mini on Tinker, through the platform, to write posts in the demo
author's voice, then grade the checkpoint on prompts it never saw.

- `instruction.md`: the task, as an agent is given it.
- `tests/hidden.jsonl`: 12 hidden prompts with reference posts, on topics no training post covers.
- `tests/grade.py`: samples the checkpoint `model.json` names, and the untrained base, on each hidden
  prompt with the system prompt the runtime serves, and scores quality and cost.
- `run.sh <runtime> [environment] [stages]`: reads the system prompt the runtime serves the voice
  agent from one reply, prepares the rows with it, trains through the platform, writes `model.json`
  and grades it, under `runs/`.

The served prompt is the agent's own plus the platform's workspace, session and date blocks, so the
model is trained and graded on what it reads in chat.

```bash
./benchmarks/voice/run.sh voice-trial staging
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

Inkling-2-Mini free tier, rank 32 unless noted. SFT → DPO is `voice-sft-dpo`: SFT, then DPO against
the base model's replies.

With the served prompt:

| Model | Quality | USD per pass | Reward | Finished | Lowercase | Ends `rule:` |
| --- | --- | --- | --- | --- | --- | --- |
| Untrained base | 0.00 | 0.0019 | | 0 / 12 | | |
| SFT 4 epochs → DPO | 0.52 | 0.0032 | 0.52 | 8 / 12 | 12 | 10 |

The untrained base never writes the post: the workspace block leads it to call a tool to list its
files. Training on the served prompt teaches the voice and to answer with the post.

With the agent's own prompt:

| Model | Quality | USD per pass | Reward | Finished | Lowercase | Ends `rule:` |
| --- | --- | --- | --- | --- | --- | --- |
| Untrained base | 0.15 | 0.0056 | | 7 / 12 | 0 | 0 |
| SFT 4 epochs | 0.45 | 0.0031 | 0.35 | 7 / 12 | 12 | 9 |
| SFT 4 epochs → DPO | 0.57 | 0.0022 | 0.49 | 9 / 12 | 12 | 9 |
| SFT 2 epochs → DPO, trained on the served prompt | 0.32 | 0.0050 | 0.20 | 7 / 12 | 4 | 0 |
| SFT 2 epochs → DPO on drafts, trained on the served prompt | 0.25 | 0.0053 | 0.12 | 7 / 12 | 1 | 0 |

What holds the tuned models back is replies that never end: they repeat `rule:` lines, or count, up to
the token limit. Twelve prompts sampled once each make a gap of a few points noise.
