"""Harbor's Pi agent on this machine's Pi subscription, alone (SubscriptionPi) or running an agent of this Recipe
(RecipePi). For an `openai-codex/` model it copies the subscription's access token into the container's Pi; never the
refresh token. RecipePi also adds Recipes and the Recipe and starts Pi with `--recipe` and `--agent`; RECIPE_DIR and
RECIPE_AGENT name them on the host."""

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
PI_AUTH = Path.home() / ".pi" / "agent" / "auth.json"
CODEX = "openai-codex"


class SubscriptionPi(Pi):
    @staticmethod
    def name() -> str:
        return "subscription-pi"

    async def install(self, environment: BaseEnvironment) -> None:
        await super().install(environment)
        if not (self.model_name or "").startswith(f"{CODEX}/"):
            return
        login = json.loads(PI_AUTH.read_text())[CODEX]
        access = {key: login[key] for key in ("type", "access", "accountId", "expires")}
        with tempfile.TemporaryDirectory() as staging:
            path = Path(staging) / "auth.json"
            path.write_text(json.dumps({CODEX: access}))
            path.chmod(0o600)
            await environment.upload_file(path, "/tmp/pi-auth.json")
        await self.exec_as_root(environment, command="chmod 644 /tmp/pi-auth.json")
        await self.exec_as_agent(
            environment,
            command="mkdir -p ~/.pi/agent && install -m 600 /tmp/pi-auth.json ~/.pi/agent/auth.json",
        )
        await self.exec_as_root(environment, command="rm -f /tmp/pi-auth.json")


class RecipePi(SubscriptionPi):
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
