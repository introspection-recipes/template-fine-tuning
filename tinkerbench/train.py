"""Train a LoRA in stages on Tinker with introspection-transform, rendered as the task calls the model.

  python3 train.py --spec spec.yaml --rows rows.jsonl [--eval-rows held-out.jsonl] [--out run.json]

The spec takes the template's `train:` shape (training/*.yaml) plus `renderer`, the tinker_cookbook renderer the task
evaluates the model with (/app/base_models.yaml); rows are introspection.training/v1 rows (`messages`, each reply to
learn `trainable: true`, and `rejected` on a preference row). It prints each step and writes the run, with the final
checkpoint, to --out. Run it with --render-only first: it renders every row and calls nothing.
"""

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import yaml
from introspection_transform.trainer import (
    RenderError,
    Stage,
    TinkerAdapter,
    render_example,
    train_stages,
)
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer


class RendererTokenizer:
    """A chat template that is the task's renderer, so training sees the prompts the evaluation sends."""

    def __init__(self, renderer: Any) -> None:
        self.renderer = renderer
        self.tokenizer = renderer.tokenizer

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        return_dict: bool = False,
    ) -> list[int]:
        messages = [{"role": m["role"], "content": m.get("content") or ""} for m in conversation]
        if add_generation_prompt:
            return self.renderer.build_generation_prompt(messages).to_ints()
        model_input, _ = self.renderer.build_supervised_example(messages)
        return model_input.to_ints()

    def decode(self, ids: list[int], **kwargs: Any) -> str:
        return self.tokenizer.decode(ids, **kwargs)


def stages(train: dict[str, Any]) -> list[Stage]:
    out = []
    for stage in train["stages"]:
        dpo = stage.get("dpo") or {}
        out.append(
            Stage(
                method=stage["method"],
                epochs=stage.get("epochs", train.get("epochs", 1)),
                max_steps=stage.get("max_steps"),
                batch_size=stage.get("batch_size", train.get("batch_size")),
                learning_rate=stage.get("learning_rate"),
                beta=dpo.get("beta", 0.1),
                rejected=stage.get("rejected"),
            )
        )
    return out


def read_rows(path: str | None) -> list[dict[str, Any]]:
    if not path:
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--eval-rows")
    parser.add_argument("--out", default="run.json")
    parser.add_argument("--render-only", action="store_true", help="render every row, call nothing")
    args = parser.parse_args()

    spec = yaml.safe_load(Path(args.spec).read_text())
    train = spec["train"]
    base_model = train["base_model"]
    renderer = renderers.get_renderer(train["renderer"], get_tokenizer(base_model))
    tokenizer = RendererTokenizer(renderer)
    stop_tokens = [t for t in renderer.get_stop_sequences() if isinstance(t, int)]
    rows, eval_rows = read_rows(args.rows), read_rows(args.eval_rows)
    max_seq_len = train.get("max_seq_len")

    if args.render_only:
        lengths, failed = [], 0
        for row in rows:
            try:
                lengths.append(len(render_example(row, tokenizer, stop_tokens, max_seq_len).tokens))
            except RenderError as error:
                failed += 1
                print(f"render failed: {error}", file=sys.stderr)
        total = sum(lengths)
        print(json.dumps({"rows": len(rows), "rendered": len(lengths), "failed": failed, "tokens": total}))
        return

    def on_step(report: Any) -> None:
        print(json.dumps(report.model_dump(mode="json")), flush=True)

    adapter = TinkerAdapter()
    run = train_stages(
        rows,
        adapter,
        tokenizer,
        stages(train),
        base_model=base_model,
        training_id=f"tinkerbench-{uuid.uuid4().hex[:8]}",
        lora_rank=train.get("lora_rank", 8),
        seed=train.get("seed", 0),
        stop_tokens=stop_tokens,
        max_seq_len=max_seq_len,
        on_step=on_step,
        eval_rows=eval_rows,
        eval_every=train.get("eval_every"),
        sampler=adapter,
    )
    Path(args.out).write_text(run.model_dump_json(indent=1))
    print(json.dumps({"checkpoint": run.path, "renderer": train["renderer"], "steps": run.steps}))


if __name__ == "__main__":
    main()
