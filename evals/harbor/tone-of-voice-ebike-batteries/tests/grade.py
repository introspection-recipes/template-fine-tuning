"""Scores the tone-of-voice agent's post: the share of the demo author's markers it has, 0 when it is not a finished post."""

import json
import re
from pathlib import Path

FRAMING = re.compile(r"^(here('s| is)|sure|certainly|i('ll| will) |let me)|```|/workspace|\bbash\b|^#", re.I | re.M)


def final_reply(trajectory: dict) -> str:
    def text(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text")
        return ""

    replies = [text(step.get("message")) for step in trajectory.get("steps") or [] if step.get("source") == "agent"]
    return ([reply for reply in replies if reply.strip()] or [""])[-1]


def checks(text: str) -> dict[str, bool]:
    lines = [line for line in text.splitlines() if line.strip()]
    paragraphs = [part for part in re.split(r"\n\s*\n", text.strip()) if part.strip()]
    words = len(text.split())
    return {
        "lowercase": sum(char.isupper() for char in text) <= 1,
        "number_first": bool(lines) and bool(re.search(r"\d", lines[0])),
        "ends_rule": bool(lines) and lines[-1].strip().lower().startswith("rule:"),
        "short_paragraphs": bool(paragraphs) and sum(len(p.split()) <= 40 for p in paragraphs) >= 0.8 * len(paragraphs),
        "length": 40 <= words <= 350,
    }


def main() -> None:
    try:
        trajectory = json.loads(Path("/logs/agent/trajectory.json").read_text())
    except (OSError, json.JSONDecodeError):
        trajectory = {}
    reply = final_reply(trajectory if isinstance(trajectory, dict) else {})
    marks = checks(reply)
    finished = bool(reply.strip()) and not FRAMING.search(reply)
    reward = sum(marks.values()) / len(marks) if finished else 0.0
    out = Path("/logs/verifier")
    out.mkdir(parents=True, exist_ok=True)
    scores = {"reward": round(reward, 4), "finished": float(finished), **{key: float(value) for key, value in marks.items()}}
    (out / "reward.json").write_text(json.dumps(scores) + "\n")
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
