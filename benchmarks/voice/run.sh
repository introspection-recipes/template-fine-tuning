#!/usr/bin/env bash
# Trains the voice agent through the platform on the demo posts, then grades the checkpoint on the
# hidden posts: ./benchmarks/voice/run.sh <runtime> [environment] [stages as JSON]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

runtime=${1:?usage: run.sh <runtime> [environment] [stages]}
environment=${2:-staging}
stages=${3:-'[{"method": "sft", "epochs": 4, "learning_rate": 1e-4},
  {"method": "dpo", "epochs": 1, "learning_rate": 1.5e-5, "dpo_beta": 0.07, "rejected": "base"}]'}
out=benchmarks/voice/runs/$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"

python3 training/voice.py prepare training/demo --chunks training/demo/chunks.jsonl \
  --rows "$out/rows.jsonl" --holdout "$out/held-out.jsonl"
training=$(introspection training start -r "$runtime" -e "$environment" --agent voice \
  --prompt "@$out/rows.jsonl" --query task.id -o table \
  --metadata "{\"training\": {\"lora_rank\": 32, \"max_seq_len\": 4096, \"stages\": $stages}}")
echo "training $training"
introspection training logs "$training" --follow
printf '{"checkpoint": %s}\n' \
  "$(introspection training get "$training" --query metadata.training_result.checkpoint -o json)" > "$out/model.json"
uv run --quiet --script benchmarks/voice/tests/grade.py --model-json "$out/model.json" --out "$out/grade.json"
