# /// script
# requires-python = ">=3.12"
# dependencies = ["introspection-transform[tinker]>=0.8.0", "transformers>=4.57", "pyyaml>=6"]
# ///
"""Grades a voice model on the hidden posts: how much of the voice it writes, and what that costs.

Each hidden prompt is sampled once, at temperature 1 as chat serves it, from the model named in model.json and from the untrained base,
with the system prompt the runtime serves (--system-file) or else the tone-of-voice agent's own. A reply scores the share of the voice's
markers it has, and 0 when it is not a finished post or copies a training post. Quality is the mean;
cost is the tokens read and written at Inkling-2-Mini's list price. The reward is the quality gained
over the untrained base, scaled down when the model costs more per pass than the base.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml
from introspection_transform.trainer import TinkerAdapter, generation_stop_tokens, prompt_tokens, sample
from introspection_transform.trainer.lora import Reply
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
RECIPE = HERE.parents[2]
BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
TOKENIZER = "thinkingmachines/Inkling-2-Mini"
# Inkling-2-Mini's list price per million tokens, though the free tier bills nothing.
PREFILL_USD, SAMPLE_USD = 0.15, 0.5
MAX_TOKENS = 1024
COPY_NGRAM = 12
FRAMING = re.compile(r"^(here('s| is)|sure|certainly|i('ll| will) |let me)|```|/workspace|\bbash\b|^#", re.I | re.M)


class ServedSampling(TinkerAdapter):
    """Tinker sampling at a temperature: the runtime serves at the provider's default, not greedily."""

    def __init__(self, temperature: float) -> None:
        super().__init__()
        self.temperature = temperature

    def sample(self, sampler, prompt, max_tokens, stop_tokens):
        params = self.types.SamplingParams(max_tokens=max_tokens, temperature=self.temperature, stop=list(stop_tokens))
        return Reply(
            self.sampled(
                sampler.client.sample(prompt=self.types.ModelInput.from_ints(prompt), num_samples=1, sampling_params=params)
            )
        )


def system_prompt(path: Path | None) -> str:
    if path:
        return path.read_text().strip()
    agent = yaml.safe_load((RECIPE / "agents" / "tone-of-voice.yaml").read_text())
    return agent["system_instructions"]["content"].strip()


def tone_of_voice_checks(text: str) -> dict[str, bool]:
    """The made-up author's markers: lowercase, a number up front, short paragraphs, a closing rule."""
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


def ngrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(words[i : i + COPY_NGRAM]) for i in range(len(words) - COPY_NGRAM + 1)}


def grade(
    model: str | None, cases: list[dict], training: set[tuple[str, ...]], system: str, temperature: float = 1.0
) -> dict:
    rows = [
        {
            "messages": [
                {"role": "system", "content": system, "trainable": False},
                {"role": "user", "content": case["prompt"], "trainable": False},
                {"role": "assistant", "content": case["post"], "trainable": True},
            ]
        }
        for case in cases
    ]
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    predictions = sample(
        rows,
        ServedSampling(temperature),
        tokenizer,
        base_model=BASE_MODEL,
        model=model,
        stop_tokens=generation_stop_tokens(TOKENIZER),
        max_tokens=MAX_TOKENS,
    )
    results, read, written = [], 0, 0
    for case, row, prediction in zip(cases, rows, predictions, strict=True):
        read += len(prompt_tokens(row, tokenizer))
        written += len(prediction.tokens)
        text = prediction.text
        checks = tone_of_voice_checks(text)
        finished = prediction.clean and bool(text.strip()) and not FRAMING.search(text)
        copied = bool(ngrams(text) & training)
        score = 0.0 if not finished or copied else sum(checks.values()) / len(checks)
        results.append(
            {"case": case["case"], "score": score, "finished": finished, "copied": copied, **checks, "reply": text}
        )
    quality = sum(result["score"] for result in results) / len(results)
    usd = (read * PREFILL_USD + written * SAMPLE_USD) / 1e6
    return {"model": model or "base", "quality": round(quality, 4), "usd_per_pass": round(usd, 6), "cases": results}


def reward(graded: dict, baseline: dict) -> float:
    """Quality gained over the untrained base, scaled down when a finished reply costs more than the base's.

    Cost is per finished reply, so a base that stops early, or never writes the post, sets no cost bar.
    """
    gain = max(0.0, min(1.0, (graded["quality"] - baseline["quality"]) / max(1e-9, 1 - baseline["quality"])))
    base_cost, cost = cost_per_finished(baseline), cost_per_finished(graded)
    return round(gain * min(1.0, base_cost / cost), 4) if cost < float("inf") else 0.0


def cost_per_finished(graded: dict) -> float:
    finished = sum(case["finished"] for case in graded["cases"])
    return graded["usd_per_pass"] / finished if finished else float("inf")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-json", type=Path, help='The submission: {"checkpoint": "tinker://..."}')
    parser.add_argument("--checkpoint", action="append", default=[], help="Another tinker:// checkpoint to grade")
    parser.add_argument("--system-file", type=Path, help="The system prompt the runtime serves")
    parser.add_argument("--cases", type=Path, default=HERE / "hidden.jsonl", help="The prompts: hidden, or dev.jsonl")
    parser.add_argument("--samples", type=int, default=1, help="Replies sampled per prompt")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature; served chat uses 1")
    parser.add_argument("--no-baseline", action="store_true", help="Skip the untrained base, and the reward")
    parser.add_argument("--out", type=Path, help="Where to write the full grade, replies included")
    args = parser.parse_args()

    checkpoints = list(args.checkpoint)
    if args.model_json:
        checkpoints.insert(0, json.loads(args.model_json.read_text())["checkpoint"])
    for checkpoint in checkpoints:
        if not str(checkpoint).startswith("tinker://"):
            print(f"{checkpoint!r} is not a tinker:// checkpoint", file=sys.stderr)
            return 1
    cases = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()] * args.samples
    training = set().union(*(ngrams(path.read_text()) for path in (RECIPE / "training" / "demo").glob("*.md")))
    system = system_prompt(args.system_file)
    baseline = None if args.no_baseline else grade(None, cases, training, system, args.temperature)
    grades = [grade(checkpoint, cases, training, system, args.temperature) for checkpoint in checkpoints]
    for graded in grades:
        if baseline:
            graded["reward"] = reward(graded, baseline)
            graded["baseline"] = {k: baseline[k] for k in ("quality", "usd_per_pass")}
    if args.out:
        args.out.write_text(json.dumps({"graded": grades[0] if len(grades) == 1 else grades, "baseline": baseline}, indent=1) + "\n")
    for graded in grades:
        summary = {k: v for k, v in graded.items() if k != "cases"}
        summary["markers"] = {
            key: sum(case[key] for case in graded["cases"])
            for key in ("finished", "copied", "lowercase", "number_first", "ends_rule", "short_paragraphs", "length")
        }
        summary["of"] = len(graded["cases"])
        print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
