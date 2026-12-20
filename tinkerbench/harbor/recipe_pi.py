"""Harbor's Pi agent, running an agent of this Recipe: Harbor installs Pi as for its own `pi` agent, then this adds
Recipes and the Recipe and starts Pi with `--recipe` and `--agent`. RECIPE_DIR and RECIPE_AGENT name them on the host."""

import json
import os
import shlex
import shutil
import tempfile
from pathlib import Path

from harbor.agents.installed.pi import Pi
from harbor.environments.base import BaseEnvironment

REMOTE_RECIPE = "/tmp/recipe"
RECIPES_PACKAGE = "@introspection-ai/recipes"


class RecipePi(Pi):
    @staticmethod
    def name() -> str:
        return "recipe-pi"

    async def install(self, environment: BaseEnvironment) -> None:
        await super().install(environment)
        recipe_dir = Path(os.environ["RECIPE_DIR"])
        with tempfile.TemporaryDirectory() as staging:
            staged = Path(staging) / "recipe"
            # evals/ holds the tasks and their tests: never inside the agent's container.
            shutil.copytree(recipe_dir, staged, ignore=shutil.ignore_patterns("evals", "runs", "harbor", "*.sh", "build.py", "__pycache__"))
            await environment.upload_dir(staged, REMOTE_RECIPE)
        peers = json.loads((recipe_dir / "package.json").read_text()).get("peerDependencies", {})
        version = peers.get(RECIPES_PACKAGE, "*")
        spec = RECIPES_PACKAGE if version == "*" else f"{RECIPES_PACKAGE}@{version}"
        await self.exec_as_agent(environment, command=f". ~/.nvm/nvm.sh; pi install {shlex.quote('npm:' + spec)}")

    def build_cli_flags(self) -> str:
        agent = shlex.quote(os.environ["RECIPE_AGENT"])
        return f"{super().build_cli_flags()} --recipe {REMOTE_RECIPE} --agent {agent} --approve".strip()
