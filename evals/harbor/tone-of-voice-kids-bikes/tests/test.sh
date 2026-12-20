#!/bin/sh
# Scores the agent's final reply against the demo author's voice, into /logs/verifier/reward.json.
set -eu
python3 /tests/grade.py
