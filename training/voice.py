"""The voice agent's training data: your own posts as replies, each with a prompt written for it.

Two steps, from the repository's root, with only the standard library:

  python3 training/voice.py prepare writing/                 # -> data/voice/chunks.jsonl
  # write each chunk's `prompt`, following its `instruction` (the Operator does this with you)
  python3 training/voice.py build                            # -> data/voice/voice.labelled.jsonl
                                                             #    data/voice/held-out.jsonl

`prepare` reads Markdown and text files (one post each), a LinkedIn export's `Shares.csv` (one post
per row) and its `Articles/*.html`. It drops posts too short to carry a voice, splits long ones at
paragraphs, and holds out whole posts, so the comparison scores writing the training never saw.
Each chunk gets a kind: rough notes, a topic brief or a stiff draft, the three ways someone asks
for a post. Its prompt is written from the chunk without reusing its phrasing, so the model learns
to supply the voice rather than copy the prompt.

`build` writes the import file, each row a training-format conversation labelled `voice-seed`,
with the voice agent's system prompt, and the held-out posts as eval cases. `--placeholder-prompts`
fills empty prompts with a one-line brief from the chunk's first sentence: enough to try the
pipeline on `training/demo/`, never to train a voice on.
"""

import argparse
import csv
import html.parser
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "agents" / "voice.yaml"
OUT = ROOT / "data" / "voice"
LABEL = "voice-seed"

MIN_WORDS = 40
MAX_WORDS = 350
HOLDOUT_FRACTION = 0.1
MIN_POSTS_FOR_HOLDOUT = 10

KINDS = {
    "notes": "Rough notes for this text: terse fragments of its points, in its order, lowercase, no full "
    "sentences and none of its phrasing.",
    "brief": "A topic brief for this text in one or two sentences: what it is about, for whom, and its "
    "angle. None of its phrasing.",
    "draft": "A stiff, generic draft of this text: the same points in flat corporate prose, as a first "
    "draft by someone else would read. None of its phrasing.",
}


class _Text(html.parser.HTMLParser):
    BLOCKS = {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "blockquote"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.BLOCKS:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def html_text(source: str) -> str:
    parser = _Text()
    parser.feed(source)
    return "".join(parser.parts)


def clean(text: str) -> str:
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text.replace("\r", ""))]
    return "\n\n".join(p for p in paragraphs if p)


def read_posts(paths: list[Path]) -> list[dict]:
    """Every post under `paths`, as {id, text}."""
    posts = []
    files = sorted(f for p in paths for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file())
    for f in files:
        name = f.name.lower()
        if name.endswith((".md", ".txt")):
            posts.append({"id": str(f.relative_to(f.parent.parent)), "text": f.read_text(errors="replace")})
        elif name.endswith(".html"):
            posts.append({"id": f.name, "text": html_text(f.read_text(errors="replace"))})
        elif name == "shares.csv":
            with f.open(newline="", encoding="utf-8", errors="replace") as handle:
                for n, row in enumerate(csv.DictReader(handle)):
                    posts.append({"id": f"share-{n}", "text": (row.get("ShareCommentary") or "").replace('""', '"')})
    return [{**post, "text": clean(post["text"])} for post in posts]


def chunks_of(text: str) -> list[str]:
    """The post split at paragraphs into pieces of at most MAX_WORDS, or whole when it fits."""
    pieces, current = [], []
    for paragraph in text.split("\n\n"):
        if current and len(" ".join(current + [paragraph]).split()) > MAX_WORDS:
            pieces.append("\n\n".join(current))
            current = []
        current.append(paragraph)
    if current:
        pieces.append("\n\n".join(current))
    return [p for p in pieces if len(p.split()) >= MIN_WORDS]


def prepare(args: argparse.Namespace) -> None:
    posts = [p for p in read_posts(args.inputs) if len(p["text"].split()) >= MIN_WORDS]
    if not posts:
        sys.exit(f"no post of {MIN_WORDS} words or more under {', '.join(map(str, args.inputs))}")
    rng = random.Random(args.seed)
    order = list(range(len(posts)))
    rng.shuffle(order)
    holdout = set(order[: round(len(posts) * HOLDOUT_FRACTION)]) if len(posts) >= MIN_POSTS_FOR_HOLDOUT else set()
    kinds = list(KINDS)
    rows = []
    for n, post in enumerate(posts):
        for m, text in enumerate(chunks_of(post["text"])):
            kind = kinds[len(rows) % len(kinds)]
            rows.append(
                {
                    "id": f"{post['id']}#{m}",
                    "split": "held-out" if n in holdout else "train",
                    "kind": kind,
                    "instruction": KINDS[kind],
                    "text": text,
                    "prompt": "",
                }
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    held = sum(row["split"] == "held-out" for row in rows)
    print(f"{len(posts)} posts, {len(rows)} chunks ({held} held out) to {args.out}")
    if len(posts) < 30:
        print(f"only {len(posts)} posts: a voice wants 30 or more; add longer writing if you have it", file=sys.stderr)


def system_prompt(path: Path = AGENT) -> str:
    """The agent's `system_instructions.content` block, read without a YAML parser."""
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "content: |") + 1
    indent = len(lines[start]) - len(lines[start].lstrip())
    body = []
    for line in lines[start:]:
        if line.strip() and len(line) - len(line.lstrip()) < indent:
            break
        body.append(line[indent:])
    return "\n".join(body).strip()


def placeholder(row: dict) -> str:
    first = re.split(r"(?<=[.!?])\s", row["text"], maxsplit=1)[0]
    return f"Write a post about: {first[:200]}"


def build(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in args.chunks.read_text().splitlines() if line.strip()]
    missing = [row["id"] for row in rows if not row["prompt"].strip()]
    if missing and not args.placeholder_prompts:
        sys.exit(f"{len(missing)} chunks have no prompt yet, the first {missing[0]}; write them, or pass --placeholder-prompts for a dry run")
    system = system_prompt()
    train, held = [], []
    for row in rows:
        prompt = row["prompt"].strip() or placeholder(row)
        if row["split"] == "train":
            messages = [
                {"role": "system", "content": system, "trainable": False},
                {"role": "user", "content": prompt, "trainable": False},
                {"role": "assistant", "content": row["text"], "trainable": True},
            ]
            train.append({"messages": messages, "metadata": {"labels": [LABEL, f"voice-{row['kind']}"]}})
        else:
            case = re.sub(r"[^a-z0-9]+", "-", row["id"].lower()).strip("-")
            held.append(
                {
                    "schema_version": 3,
                    "case": f"voice-{case}",
                    "name": f"voice-{case}",
                    "input": {"history": [], "prompt": prompt},
                    "expected": {"post": row["text"], "kind": row["kind"]},
                }
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.holdout.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in train))
    args.holdout.write_text("".join(json.dumps(row) + "\n" for row in held))
    print(f"{len(train)} rows to {args.out}; {len(held)} held-out cases to {args.holdout}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the voice agent's training data from your own posts.")
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("prepare", help="split posts into chunks and hold some out")
    p.add_argument("inputs", nargs="+", type=Path, help="files or folders: .md, .txt, Shares.csv, Articles/*.html")
    p.add_argument("--out", type=Path, default=OUT / "chunks.jsonl")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=prepare)
    b = steps.add_parser("build", help="write the import file and the held-out cases")
    b.add_argument("--chunks", type=Path, default=OUT / "chunks.jsonl")
    b.add_argument("--out", type=Path, default=OUT / "voice.labelled.jsonl")
    b.add_argument("--holdout", type=Path, default=OUT / "held-out.jsonl")
    b.add_argument("--placeholder-prompts", action="store_true", help="a dry run: fill empty prompts from first sentences")
    b.set_defaults(run=build)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
