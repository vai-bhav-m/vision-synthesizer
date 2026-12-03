"""CLI commands used by the MCP layer: init and generate --events-json."""

from __future__ import annotations

import subprocess
import sys

import pytest
import yaml

from synthesizer.cli import main
from synthesizer.spec import DatasetSpec


def test_init_lists_templates(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main(["init"])
    out = capsys.readouterr().out
    assert "bin_picking" in out and "custom_mesh" in out
    assert list(tmp_path.iterdir()) == []


def test_init_copies_template_and_refuses_overwrite(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main(["init", "bin_picking"])
    dest = tmp_path / "bin_picking.yaml"
    assert dest.is_file()
    DatasetSpec.model_validate(yaml.safe_load(dest.read_text()))

    dest.write_text("# my edits\n")
    with pytest.raises(SystemExit) as e:
        main(["init", "bin_picking"])
    assert "already exists" in str(e.value.code)
    assert dest.read_text() == "# my edits\n"

    main(["init", "custom_mesh", "sub.yaml"])
    assert (tmp_path / "sub.yaml").is_file()


def test_init_unknown_template(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        main(["init", "nope"])
    assert "unknown template" in str(e.value.code)


def test_generate_events_json_missing_mesh_fails_before_render(tmp_path):
    spec = {
        "name": "missing",
        "num_frames": 1,
        "output_dir": "out",
        "objects": [{"name": "part", "category": "part", "source": {"file": "assets/nope.stl"}}],
    }
    path = tmp_path / "missing.yaml"
    path.write_text(yaml.safe_dump(spec))
    r = subprocess.run(
        [sys.executable, "-m", "synthesizer.cli", "generate", str(path), "--events-json"],
        capture_output=True, text=True, timeout=60, cwd=tmp_path,
    )
    assert r.returncode != 0
    assert "file not found" in r.stderr
    assert not (tmp_path / "out").exists()
