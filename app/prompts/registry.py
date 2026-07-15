"""
Prompt registry: prompts are versioned, file-backed, and loaded at runtime
rather than hardcoded in agent logic. This lets you diff prompt changes,
roll back a bad version, and run regression evals before promoting a new
version to production (see app/eval/regression_runner.py).

Layout convention:
    app/prompts/templates/<name>/v<N>.yaml

Each file contains:
    system: <system prompt text>
    metadata:
        author: ...
        changelog: ...
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

TEMPLATES_DIR = Path(__file__).parent / "templates"


@dataclass
class PromptVersion:
    name: str
    version: int
    system: str
    metadata: dict


class PromptRegistry:
    def __init__(self, templates_dir: Path = TEMPLATES_DIR):
        self.templates_dir = templates_dir

    def _versions_for(self, name: str) -> list[int]:
        folder = self.templates_dir / name
        if not folder.exists():
            raise FileNotFoundError(f"No prompt template folder for '{name}'")
        versions = []
        for f in folder.glob("v*.yaml"):
            m = re.match(r"v(\d+)\.yaml", f.name)
            if m:
                versions.append(int(m.group(1)))
        if not versions:
            raise FileNotFoundError(f"No versioned prompts found for '{name}'")
        return sorted(versions)

    def latest_version(self, name: str) -> int:
        return self._versions_for(name)[-1]

    def get(self, name: str, version: int | None = None) -> PromptVersion:
        version = version or self.latest_version(name)
        path = self.templates_dir / name / f"v{version}.yaml"
        data = yaml.safe_load(path.read_text())
        return PromptVersion(
            name=name,
            version=version,
            system=data["system"],
            metadata=data.get("metadata", {}),
        )


registry = PromptRegistry()
