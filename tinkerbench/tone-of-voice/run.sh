#!/usr/bin/env bash
# Trains the tone-of-voice agent through the platform on the demo posts, then grades the checkpoint on the
# hidden posts: ./tinkerbench/tone-of-voice/run.sh <runtime> [environment] [stages as JSON]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

runtime=${1:?usage: run.sh <runtime> [environment] [stages]}
environment=${2:-staging}
stages=${3:-'[{"method": "sft", "epochs": 8, "learning_rate": 1e-4},
  {"method": "dpo", "epochs": 2, "learning_rate": 3e-5, "dpo_beta": 0.1, "rejected": "base"}]'}
out=tinkerbench/tone-of-voice/runs/$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"

# The system prompt the runtime serves the tone-of-voice agent, read from one reply's conversation.
probe=$(introspection tasks create -r "$runtime" -e "$environment" --agent tone-of-voice \
  --prompt "notes: a short test post." --query task.id -o table)
introspection tasks stream "$probe" > /dev/null
served_prompt() {
  introspection conversations export "$probe" 2>/dev/null | python3 -c '
import json, sys
for line in sys.stdin:
    parts = json.loads(line).get("attributes", {}).get("gen_ai", {}).get("system_instructions")
    if parts:
        sys.stdout.write("".join(part["content"] for part in parts))
        sys.exit(0)
sys.exit(1)
'
}
# Telemetry lands a little after the reply ends.
for _ in $(seq 12); do served_prompt > "$out/system.txt" && break; sleep 10; done
[ -s "$out/system.txt" ] || { echo "the reply's conversation carried no system prompt" >&2; exit 1; }

python3 training/tone-of-voice.py prepare training/demo --chunks training/demo/chunks.jsonl \
  --rows "$out/rows.jsonl" --holdout "$out/held-out.jsonl" --system-file "$out/system.txt"
training=$(introspection training start -r "$runtime" -e "$environment" --agent tone-of-voice \
  --prompt "@$out/rows.jsonl" --query task.id -o table \
  --metadata "{\"training\": {\"lora_rank\": 32, \"max_seq_len\": 4096, \"stages\": $stages}}")
echo "training $training"
introspection training logs "$training" --follow
printf '{"checkpoint": %s}\n' \
  "$(introspection training get "$training" --query metadata.training_result.checkpoint -o json)" > "$out/model.json"
uv run --quiet --script tinkerbench/tone-of-voice/tests/grade.py --model-json "$out/model.json" \
  --system-file "$out/system.txt" --samples 3 --out "$out/grade.json"
