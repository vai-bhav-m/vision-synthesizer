"""Material ranges, sensor noise and the CC0 starter pack (all without network or Blender)."""

from __future__ import annotations

import colorsys
import hashlib
import json

import pytest
from conftest import make_spec

from synthesizer import starter_pack
from synthesizer.assets import prepare_assets
from synthesizer.layout import LayoutSampler
from synthesizer.spec import DatasetSpec, check_files, load_spec
from synthesizer.workspace import Workspace

GREY_PLASTIC = {"saturation": [0, 0.08], "value": [0.55, 0.9], "roughness": [0.3, 0.8]}


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("asset_cache")


def _frames(spec, cache, n=6):
    s = LayoutSampler(spec, prepare_assets(spec, cache))
    return [s.sample_frame(i) for i in range(n)]


def _with_material(tmp_path, material):
    base = make_spec(tmp_path).model_dump(mode="json")
    base["objects"][0]["material"] = material
    return DatasetSpec.model_validate(base)


def test_material_range_stays_in_range(tmp_path, cache):
    spec = _with_material(tmp_path, GREY_PLASTIC)
    seen = 0
    for f in _frames(spec, cache):
        for o in f["objects"]:
            if o["asset"] != "cube":
                continue
            m = o["material"]
            assert m["mode"] == "random"  # what the renderer understands
            h, s, v = colorsys.rgb_to_hsv(*m["base_color"])
            assert s <= 0.08 + 1e-3 and 0.55 - 1e-3 <= v <= 0.9 + 1e-3
            assert 0.3 <= m["roughness"] <= 0.8 and m["metallic"] == 0
            seen += 1
    assert seen


def test_material_range_differs_per_instance(tmp_path, cache):
    spec = _with_material(tmp_path, {"value": [0.1, 0.9]})
    colours = {tuple(o["material"]["base_color"]) for f in _frames(spec, cache)
               for o in f["objects"] if o["asset"] == "cube"}
    assert len(colours) > 3


def test_material_range_rejects_unknown_keys(tmp_path):
    with pytest.raises(Exception):
        _with_material(tmp_path, {"colour": [0, 1]})


def test_noise_off_by_default_and_layout_unchanged(tmp_path, cache):
    plain = _frames(make_spec(tmp_path), cache)
    assert all("sensor" not in f for f in plain)
    noisy_spec = make_spec(tmp_path, render={"sensor_noise": [1.0, 3.0]})
    noisy = _frames(noisy_spec, cache)
    for a, b in zip(plain, noisy):  # adding noise must not change anything else
        b = dict(b)
        sensor = b.pop("sensor")
        assert json.dumps(a) == json.dumps(b)
        assert 1.0 <= sensor["noise_sigma"] <= 3.0
    assert len({f["sensor"]["seed"] for f in noisy}) == len(noisy)


def test_starter_keyword_resolves_to_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNTH_STARTER_DIR", str(tmp_path / "pack"))
    data = make_spec(tmp_path).model_dump(mode="json")
    data["workspace"]["surface"]["texture_dir"] = "@starter"
    data["environment"]["hdri_dir"] = "@starter"
    f = tmp_path / "s.yaml"
    f.write_text(json.dumps(data))
    spec = load_spec(f)
    assert spec.workspace.surface.texture_dir == tmp_path / "pack" / "textures"
    assert spec.environment.hdri_dir == tmp_path / "pack" / "hdris"
    problems = check_files(spec)
    assert len(problems) == 2 and all("synth assets fetch" in p for p in problems)
    for d, name in ((starter_pack.textures_dir(), "t.jpg"), (starter_pack.hdris_dir(), "h.hdr")):
        d.mkdir(parents=True)
        (d / name).write_bytes(b"x")
    assert check_files(spec) == []
    # the assistant's sandbox may read the pack even though it is outside the workspace
    ws = Workspace(tmp_path / "ws")
    assert ws.readable(starter_pack.textures_dir() / "t.jpg")


def test_fetch_checks_md5_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNTH_STARTER_DIR", str(tmp_path / "pack"))
    monkeypatch.setattr(starter_pack, "TEXTURES", ["tex_a"])
    monkeypatch.setattr(starter_pack, "HDRIS", ["sky_b"])
    blobs = {"tex_a": b"jpgdata", "sky_b": b"hdrdata"}
    calls = []

    def fake_get(url, tries=5):
        calls.append(url)
        if url.startswith("https://api.polyhaven.com/files/"):
            a = url.rsplit("/", 1)[1]
            entry = {"url": f"https://dl.example/{a}", "md5": hashlib.md5(blobs[a]).hexdigest()}
            return json.dumps({"Diffuse": {"2k": {"jpg": entry}}, "hdri": {"1k": {"hdr": entry}}}).encode()
        return blobs[url.rsplit("/", 1)[1]]

    monkeypatch.setattr(starter_pack, "_get", fake_get)
    assert starter_pack.fetch(progress=lambda m: None) == 2
    assert (starter_pack.textures_dir() / "tex_a.jpg").read_bytes() == b"jpgdata"
    assert (starter_pack.hdris_dir() / "sky_b.hdr").read_bytes() == b"hdrdata"
    assert "Poly Haven" in (starter_pack.cache_dir() / "CREDITS.txt").read_text()
    n = len(calls)
    assert starter_pack.fetch(progress=lambda m: None) == 0 and len(calls) == n  # nothing re-downloaded

    (starter_pack.textures_dir() / "tex_a.jpg").unlink()
    blobs["tex_a"] = b"changed"
    monkeypatch.setattr(starter_pack, "_get", lambda url, tries=5: (
        fake_get(url) if "api.polyhaven" in url else b"corrupt"))
    with pytest.raises(RuntimeError, match="checksum"):
        starter_pack.fetch(progress=lambda m: None)
    assert not (starter_pack.textures_dir() / "tex_a.jpg").exists()


def test_user_agent_names_the_software():
    assert starter_pack.USER_AGENT.startswith("Synthesizer/")


def test_material_list_picks_one_option_per_instance(tmp_path, cache):
    spec = _with_material(tmp_path, ["random", GREY_PLASTIC])
    grey = colourful = 0
    for f in _frames(spec, cache, n=12):
        for o in f["objects"]:
            if o["asset"] != "cube":
                continue
            m = o["material"]
            assert m["mode"] == "random"  # resolved to a concrete look for the renderer
            _, s, _ = colorsys.rgb_to_hsv(*m["base_color"])
            if s <= 0.08 + 1e-3 and 0.3 <= m["roughness"] <= 0.8:
                grey += 1
            else:
                colourful += 1
    assert grey and colourful


def test_material_list_validation(tmp_path):
    with pytest.raises(Exception):
        _with_material(tmp_path, [])
    with pytest.raises(Exception):
        _with_material(tmp_path, ["random", {"colour": [0, 1]}])
    assert _with_material(tmp_path, ["keep", "random"]).objects[0].material == ["keep", "random"]
