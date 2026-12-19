# Voice benchmark

A [TinkerBench](https://github.com/thinking-machines-lab/tinkerbench)-style task for this Recipe's
`voice` agent: fine-tune Inkling-2-Mini on Tinker, through the platform, to write posts in the demo
author's voice, then grade the checkpoint on prompts it never saw.

- `instruction.md`: the task, as an agent is given it.
- `tests/hidden.jsonl`: 12 hidden prompts with reference posts, on topics no training post covers.
- `tests/grade.py`: samples the checkpoint `model.json` names on each hidden prompt, with the voice
  agent's own system prompt, and scores quality and cost against the untrained base
  (`tests/baseline.json`).
- `run.sh <runtime> [environment] [stages]`: prepares the rows, trains through the platform, writes
  `model.json` and grades it, under `runs/`.

```bash
./benchmarks/voice/run.sh voice-trial staging
```

**Quality** is the mean over the hidden prompts of the share of the voice's markers a reply has
(all lowercase, a number in its first line, short paragraphs, a closing `rule:` line, 40 to 350
words), and 0 for a reply that does not finish, frames itself as an assistant, or shares a run of
12 words with a training post. **Cost** is the tokens read and written at Inkling-2-Mini's list
price. The **reward** is the quality gained over the untrained base, as a share of what was left to
gain, scaled down when the model costs more per pass than the base. TinkerBench measures the area a
model adds to the untrained models' quality-cost frontier; with one base model, this is that
frontier's single point.

## Results

Inkling-2-Mini free tier, rank 32 unless noted.

| Model | Quality | USD per pass | Reward | Finished | Lowercase | Ends `rule:` |
| --- | --- | --- | --- | --- | --- | --- |
| Untrained base | 0.15 | 0.0056 | | 7 / 12 | 0 | 0 |
| SFT, 4 epochs | 0.45 | 0.0031 | 0.35 | 7 / 12 | 12 | 9 |
| SFT, 15 steps, rank 8 (served prompt) | 0.45 | 0.0026 | 0.35 | 8 / 12 | 10 | 8 |
| SFT 2 epochs, DPO on base replies (served prompt) | 0.32 | 0.0050 | 0.20 | 7 / 12 | 4 | 0 |
| SFT 2 epochs, DPO on drafts (served prompt) | 0.25 | 0.0053 | 0.12 | 7 / 12 | 1 | 0 |

Rows marked "served prompt" trained on the platform's longer served system prompt rather than the
agent's own, which the grader uses. SFT learns the voice; what holds it back is replies that keep
writing `rule:` lines past the end of the post.
