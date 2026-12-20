"""Fetch one TinkerBench task into evals/harbor/local/<task>, ready for run.sh.

  python3 build.py [task] [--budget USD] [--minutes N]

It clones TinkerBench at REVISION, copies the task, and bakes introspection-transform into its image, since the
agent has no network. --budget lowers the agent's Tinker budget (task.toml, the gateway and the instruction) and caps
grading at twice it; --minutes caps the agent's time. Nothing it fetches is ever committed: evals/ is ignored.
"""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = "https://github.com/thinking-machines-lab/tinkerbench.git"
REVISION = "ecfd46f751729b53bcdff19cbdfd5e91e2526a2a"
PACKAGES = "introspection-transform==0.9.0 ag-ui-protocol==1.0.0"
HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("task", nargs="?", default="contract-clauses")
    parser.add_argument("--budget", type=float, help="the agent's Tinker budget in USD")
    parser.add_argument("--minutes", type=int, help="the agent's time limit")
    args = parser.parse_args()

    out = HERE / "evals" / "harbor" / "local" / args.task
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "init", "-q", tmp], check=True)
        subprocess.run(["git", "-C", tmp, "fetch", "-q", "--depth", "1", REPO, REVISION], check=True)
        subprocess.run(["git", "-C", tmp, "checkout", "-q", "FETCH_HEAD"], check=True)
        if subprocess.run(["git", "-C", tmp, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() != REVISION:
            raise SystemExit(f"TinkerBench is not at {REVISION}")
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(Path(tmp) / "tasks" / args.task, out)

    dockerfile = out / "environment" / "Dockerfile"
    dockerfile.write_text(dockerfile.read_text() + f"RUN pip install --no-cache-dir --no-deps {PACKAGES}\n")

    task = out / "task.toml"
    text = task.read_text()
    if args.budget is not None:
        text = re.sub(r"(?m)^budget_usd = .*$", f"budget_usd = {args.budget}", text)
        text = re.sub(r"(?m)^verify_budget_usd = .*$", f"verify_budget_usd = {args.budget * 2}", text)
        runner = out / "environment" / "tinkerbench-runner" / "runner.json"
        config = json.loads(runner.read_text())
        old = config["budget_usd"]
        config["budget_usd"] = args.budget
        runner.write_text(json.dumps(config, indent=1) + "\n")
        student = out / "tests" / "tb_student.json"
        grading = json.loads(student.read_text())
        grading["verify_budget_usd"] = args.budget * 2
        student.write_text(json.dumps(grading, indent=1) + "\n")
        instruction = out / "instruction.md"
        instruction.write_text(instruction.read_text().replace(f"budget of {old:g} USD", f"budget of {args.budget:g} USD"))
    if args.minutes is not None:
        text = re.sub(r"(?ms)(^\[agent\].*?^timeout_sec = ).*?$", rf"\g<1>{args.minutes * 60}.0", text, count=1)
    task.write_text(text)
    print(out)


if __name__ == "__main__":
    main()
