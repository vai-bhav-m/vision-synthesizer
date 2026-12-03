"""Shared fixtures for the synthesizer test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from synthesizer.spec import DatasetSpec


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "blender: end-to-end test that renders with Blender (slow; needs bpy)"
    )


def make_spec(tmp_path: Path, **overrides) -> DatasetSpec:
    """A small valid spec; ``overrides`` are merged into the top-level dict."""
    data = {
        "name": "test",
        "seed": 7,
        "num_frames": 2,
        "output_dir": str(tmp_path / "out"),
        "objects": [
            {"name": "cube", "category": "box", "source": {"primitive": "box"}, "count": [2, 3]},
            {"name": "ball", "category": "sphere", "source": {"primitive": "sphere"}, "count": 2},
        ],
        "distractors": {"count": [1, 3], "primitives": ["box", "cylinder"]},
        "physics": {"settle_time_s": 1.0},
    }
    data.update(overrides)
    return DatasetSpec.model_validate(data)


@pytest.fixture
def spec_factory(tmp_path):
    return lambda **kw: make_spec(tmp_path, **kw)
