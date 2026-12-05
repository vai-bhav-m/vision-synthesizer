"""The workspace: the one folder an AI client may write to.

Layout::

    <root>/
      <name>.yaml        dataset specs (relative paths inside resolve against <root>)
      assets/            user meshes, textures, HDRIs (any layout)
      datasets/<name>/   generated datasets
      previews/          quick preview renders, keyed by spec content
      jobs/              background generation jobs (status JSON + log)

Writes are only allowed under <root>. Reads are allowed under <root> and any
extra read-only folders the user lists (e.g. a CAD library).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml
from pydantic import ValidationError

from . import starter_pack
from .spec import DatasetSpec, FileSource, check_files, resolve_paths

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class WorkspaceError(ValueError):
    """A request the workspace rules refuse; the message is shown to the AI."""


def format_validation_error(e: ValidationError) -> str:
    lines = []
    for err in e.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "(top level)"
        lines.append(f"- {loc}: {err['msg']}")
    return "\n".join(lines)


class Workspace:
    def __init__(self, root: str | Path, read_dirs: list[str | Path] | None = None):
        self.root = Path(root).expanduser().resolve()
        self.read_dirs = [Path(d).expanduser().resolve() for d in (read_dirs or [])]
        for sub in ("assets", "datasets", "previews", "jobs"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ paths
    def _absolute(self, path: str | Path) -> Path:
        p = Path(path).expanduser()
        return (p if p.is_absolute() else self.root / p).resolve()

    @staticmethod
    def _within(p: Path, base: Path) -> bool:
        return p == base or base in p.parents

    def readable(self, path: str | Path) -> Path:
        p = self._absolute(path)
        if any(self._within(p, b) for b in [self.root, *self.read_dirs, starter_pack.cache_dir().resolve()]):
            return p
        raise WorkspaceError(
            f"{p} is outside the workspace ({self.root}) and the read-only folders "
            f"({', '.join(map(str, self.read_dirs)) or 'none configured'})."
        )

    def writable(self, path: str | Path) -> Path:
        p = self._absolute(path)
        if self._within(p, self.root):
            return p
        raise WorkspaceError(f"{p} is outside the workspace ({self.root}); writes are only allowed there.")

    # ------------------------------------------------------------------ specs
    def spec_path(self, name: str) -> Path:
        if not NAME_RE.match(name):
            raise WorkspaceError(f"invalid spec name {name!r}: use letters, digits, '_' or '-'")
        return self.root / f"{name}.yaml"

    def parse_spec(self, text: str) -> DatasetSpec:
        """Validate spec YAML; relative paths resolve against the workspace root."""
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise WorkspaceError(f"not valid YAML: {e}") from None
        if not isinstance(data, dict):
            raise WorkspaceError("the spec must be a YAML mapping")
        try:
            spec = DatasetSpec.model_validate(data)
        except ValidationError as e:
            raise WorkspaceError("spec is invalid:\n" + format_validation_error(e)) from None
        spec = resolve_paths(spec, self.root)
        self.check_spec(spec)
        return spec

    def check_spec(self, spec: DatasetSpec) -> None:
        self.writable(spec.output_dir)
        inputs = [o.source.file for o in spec.objects if isinstance(o.source, FileSource)]
        inputs += [spec.distractors.asset_dir, spec.workspace.surface.texture_dir, spec.environment.hdri_dir]
        for p in inputs:
            if p is not None:
                self.readable(p)
        problems = check_files(spec)
        if problems:
            raise WorkspaceError("spec refers to missing files:\n- " + "\n- ".join(problems))

    def load_spec(self, name: str) -> DatasetSpec:
        path = self.spec_path(name)
        if not path.is_file():
            raise WorkspaceError(f"no spec named {name!r}; saved specs: {', '.join(self.spec_names()) or 'none'}")
        return self.parse_spec(path.read_text())

    def spec_names(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.yaml"))

    def dataset_dir(self, name: str) -> Path:
        if not NAME_RE.match(name):
            raise WorkspaceError(f"invalid dataset name {name!r}")
        return self.root / "datasets" / name


def content_hash(spec: DatasetSpec) -> str:
    """Hash of what a spec *contains*, ignoring size and quality settings.

    Changing num_frames, output_dir or render quality after a preview does not
    change what the dataset looks like, so the preview still counts.
    """
    data = spec.model_dump(mode="json", exclude={"num_frames", "output_dir", "render"})
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
