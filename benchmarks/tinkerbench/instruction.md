We want a model that writes posts in one author's voice: given rough notes, a topic brief or a stiff
draft, it replies with only the finished post, written the way this author writes. It should sound
like them without copying them, and be cheap to run.

`training/demo/` has 40 of the author's posts, and `training/demo/chunks.jsonl` a prompt written for
each. The test prompts are about other topics and are not in this repository. The model is called
with the `tone-of-voice` agent's own system prompt (`agents/tone-of-voice.yaml`) and one user message, and sampled
once per prompt.

Train it through the platform: this Recipe's `tone-of-voice` agent and its spec,
`training/tone-of-voice-sft-dpo.yaml`, on Tinker's `thinkingmachines/Inkling-2-Mini:peft:65536:free`.
`training/tone-of-voice.py prepare` writes the rows, `introspection training start` runs a training, and
`introspection training logs --follow` reports it. Choose the stages and settings yourself.

Write `model.json` as `{"checkpoint": "tinker://.../sampler_weights/..."}`, naming a checkpoint a
training in this project saved. The checkpoint it names when you finish is the one graded.

Your model is graded on the hidden prompts on two things: quality, the share of the voice it writes
(a finished post with none of an assistant's framing, in the author's markers, sharing no long run
of words with a training post), and inference cost, the tokens it reads and writes at
Inkling-2-Mini's list price. Your score is the quality gained over the untrained base model, scaled
down if your model costs more per pass than the base.
