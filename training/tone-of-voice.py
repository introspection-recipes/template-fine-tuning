"""The tone-of-voice agent's training data: your own posts as replies, each with a prompt written for it.

One command, run again as prompts are written, from the repository's root and with only the
standard library:

  python3 training/tone-of-voice.py prepare writing/      # chunks, rows and held-out cases under data/tone-of-voice/
  # write each new chunk's `prompt` in data/tone-of-voice/chunks.jsonl, following its `instruction`
  python3 training/tone-of-voice.py prepare writing/      # again: the rows now include those chunks

It reads Markdown and text files (one post each), a LinkedIn export's `Shares.csv` (one post per
row) and its `Articles/*.html`, drops posts too short to carry a voice and splits long ones at
paragraphs. Each chunk gets a kind: rough notes, a topic brief or a stiff draft, the three ways
someone asks for a post. Its prompt is written from the chunk without reusing its phrasing, so the
model learns to supply the voice rather than copy the prompt. Whole posts are held out, so the
comparison scores writing the training never saw.

A chunk keeps its kind, split and prompt across runs, so adding writing later only adds chunks to
write prompts for; a chunk whose text changed loses its prompt. The rows are training-format
conversations labelled `tone-of-voice-seed`, one per chunk for SFT, and for each stiff draft a pair too,
the post preferred over the draft itself, for DPO. Their system message is the tone-of-voice agent's, or `--system-file`
for the prompt the runtime actually sends. `--placeholder-prompts` fills missing prompts with a
one-line brief from the chunk's first sentence: enough to try the pipeline, never to train a voice.
"""

import argparse
import csv
import hashlib
import html.parser
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "agents" / "tone-of-voice.yaml"
OUT = ROOT / "data" / "tone-of-voice"
LABEL = "tone-of-voice-seed"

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


def bucket(key: str) -> float:
    """A stable number in [0, 1) for `key`, so a chunk's kind and a post's split never reshuffle."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0x100000000


def chunk_rows(posts: list[dict], known: dict[str, dict]) -> list[dict]:
    """Every post's chunks, keeping what `known` already holds for a chunk whose text is unchanged."""
    holdout = len(posts) >= MIN_POSTS_FOR_HOLDOUT
    kinds = list(KINDS)
    rows = []
    for post in posts:
        split = "held-out" if holdout and bucket("split:" + post["id"]) < HOLDOUT_FRACTION else "train"
        for m, text in enumerate(chunks_of(post["text"])):
            chunk_id = f"{post['id']}#{m}"
            old = known.get(chunk_id)
            if old and old["text"] == text:
                rows.append(old)
                continue
            kind = kinds[int(bucket("kind:" + chunk_id) * len(kinds))]
            rows.append(
                {"id": chunk_id, "split": split, "kind": kind, "instruction": KINDS[kind], "text": text, "prompt": ""}
            )
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def prepare(args: argparse.Namespace) -> None:
    posts = [p for p in read_posts(args.inputs) if len(p["text"].split()) >= MIN_WORDS]
    if not posts:
        sys.exit(f"no post of {MIN_WORDS} words or more under {', '.join(map(str, args.inputs))}")
    known = {}
    if args.chunks.exists():
        known = {row["id"]: row for row in map(json.loads, args.chunks.read_text().splitlines()) if row}
    chunks = chunk_rows(posts, known)
    write_jsonl(args.chunks, chunks)

    system = args.system_file.read_text().strip() if args.system_file else system_prompt()
    train, pairs, held, waiting = [], [], [], 0
    for row in chunks:
        prompt = row["prompt"].strip() or (placeholder(row) if args.placeholder_prompts else "")
        if not prompt:
            waiting += 1
            continue
        if row["split"] == "train":
            messages = [
                {"role": "system", "content": system, "trainable": False},
                {"role": "user", "content": prompt, "trainable": False},
                {"role": "assistant", "content": row["text"], "trainable": True},
            ]
            train.append({"messages": messages, "metadata": {"labels": [LABEL, f"tone-of-voice-{row['kind']}"]}})
            if row["kind"] == "draft":
                stiff = re.sub(r"^draft:\s*", "", prompt, flags=re.IGNORECASE)
                pairs.append(
                    {
                        "messages": messages,
                        "rejected": [{"role": "assistant", "content": stiff}],
                        "metadata": {"labels": [LABEL, "tone-of-voice-pair"]},
                    }
                )
        else:
            case = "tone-of-voice-" + re.sub(r"[^a-z0-9]+", "-", row["id"].lower()).strip("-")
            held.append(
                {
                    "schema_version": 3,
                    "case": case,
                    "name": case,
                    "input": {"history": [], "prompt": prompt},
                    "expected": {"post": row["text"], "kind": row["kind"]},
                }
            )
    write_jsonl(args.rows, train + pairs)
    write_jsonl(args.holdout, held)
    print(
        f"{len(posts)} posts, {len(chunks)} chunks: {len(train)} rows and {len(pairs)} pairs to {args.rows}, "
        f"{len(held)} held-out cases to {args.holdout}"
    )
    if waiting:
        print(f"{waiting} chunks still need a prompt in {args.chunks}; write them and run prepare again", file=sys.stderr)
    if len(posts) < 30:
        print(f"only {len(posts)} posts: a voice wants 30 or more; add longer writing if you have it", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the tone-of-voice agent's training data from your own posts.")
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("prepare", help="chunk posts, keep written prompts, and write the rows and held-out cases")
    p.add_argument("inputs", nargs="+", type=Path, help="files or folders: .md, .txt, Shares.csv, Articles/*.html")
    p.add_argument("--chunks", type=Path, default=OUT / "chunks.jsonl", help="the chunks and their prompts")
    p.add_argument("--rows", type=Path, default=OUT / "tone-of-voice.labelled.jsonl", help="the training rows to import")
    p.add_argument("--holdout", type=Path, default=OUT / "held-out.jsonl", help="the held-out cases")
    p.add_argument("--system-file", type=Path, help="the system prompt the runtime sends, in place of the agent's")
    p.add_argument("--placeholder-prompts", action="store_true", help="a dry run: fill missing prompts from first sentences")
    p.set_defaults(run=prepare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
