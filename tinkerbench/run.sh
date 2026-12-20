#!/usr/bin/env bash
# run.sh <run-name> <agent> [task] [model]: one Harbor trial of a task build.py fetched.
# Agents: pi (Harbor's own Pi, the baseline) or stages (this folder's Recipe agent, whose model should match). The model defaults to
# openai-codex/gpt-6.2-sol on this machine's Pi subscription; anthropic/<id> uses Pi's Claude subscription instead.
# ENV_FILE (0600) holds TINKER_API_KEY; the subscription's access token never enters argv.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RUN=$1; AGENT=$2; TASK=${3:-contract-clauses}; MODEL=${4:-openai-codex/gpt-6.2-sol}
TB=$HERE/evals/harbor/local/$TASK
[ -d "$TB" ] || { echo "no task in $TB: run python3 build.py $TASK" >&2; exit 2; }
: "${ENV_FILE:?set ENV_FILE to a 0600 file holding TINKER_API_KEY}"
OUT=$HERE/runs/$RUN/$AGENT; mkdir -p "$OUT"
ENVS=$(mktemp); chmod 600 "$ENVS"; trap 'rm -f "$ENVS"' EXIT
cat "$ENV_FILE" > "$ENVS"
hosts=()
case $MODEL in
  anthropic/*)
    python3 -c "import json,os,sys;sys.stdout.write('ANTHROPIC_OAUTH_TOKEN='+json.load(open(os.path.expanduser('~/.pi/agent/auth.json')))['anthropic']['access']+'\n')" >> "$ENVS"
    hosts=(--allow-agent-host api.anthropic.com) ;;
  openai-codex/*) hosts=(--allow-agent-host chatgpt.com) ;;
esac
case $AGENT in
  pi) agent=(-a recipe_pi:SubscriptionPi) ;;
  stages) agent=(-a recipe_pi:RecipePi); export RECIPE_DIR=$HERE RECIPE_AGENT=stages ;;
  *) echo "unknown agent: $AGENT" >&2; exit 2 ;;
esac
export PYTHONPATH=$HERE/harbor${PYTHONPATH:+:$PYTHONPATH}
harbor run -p "$TB" "${agent[@]}" -m "$MODEL" --env-file "$ENVS" "${hosts[@]}" -o "$OUT" --job-name "$TASK" -y
