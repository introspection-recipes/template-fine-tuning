#!/usr/bin/env bash
# run.sh <run-name> <agent> [task] [model]: one Harbor trial of a task build.py fetched.
# Agents: pi (Harbor's own Pi, the baseline) or stages (this folder's Recipe agent). The model defaults to
# anthropic/claude-sonnet-5-5 on the Pi subscription; any Pi model works, such as openrouter/<id>.
# Credentials come only from ENV_FILE (0600): TINKER_API_KEY, plus OPENROUTER_API_KEY for an OpenRouter model.
# Without a provider key, the Pi subscription's access token is added to a private copy of it.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RUN=$1; AGENT=$2; TASK=${3:-contract-clauses}; MODEL=${4:-anthropic/claude-sonnet-5-5}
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
  openrouter/*) hosts=(--allow-agent-host openrouter.ai) ;;
esac
case $AGENT in
  pi) agent=(-a pi) ;;
  stages) agent=(-a recipe_pi:RecipePi); export RECIPE_DIR=$HERE RECIPE_AGENT=stages ;;
  *) echo "unknown agent: $AGENT" >&2; exit 2 ;;
esac
export PYTHONPATH=$HERE/harbor${PYTHONPATH:+:$PYTHONPATH}
harbor run -p "$TB" "${agent[@]}" -m "$MODEL" --env-file "$ENVS" "${hosts[@]}" -o "$OUT" --job-name "$TASK" -y
