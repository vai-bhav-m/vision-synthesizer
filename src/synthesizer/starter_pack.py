"""Starter pack: free (CC0) table textures and HDRI environments, fetched on request.

Textured surfaces and real lighting are the single biggest win we measured for
synthetic-to-real transfer (experiments/tless/learnings.md, observation 10), but a new
user may not have a texture library. ``synth assets fetch`` downloads this curated set
from Poly Haven (https://polyhaven.com, all CC0) into a local cache, and a spec uses it
with::

    workspace: {surface: {texture_dir: "@starter"}}
    environment: {hdri_dir: "@starter"}

The list is the exact set validated in the T-LESS study: 40 surface textures (2k diffuse
JPG) and 20 HDRIs (1k), about 145 MB. Asset content powered by Poly Haven.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__

KEYWORD = "@starter"
API = "https://api.polyhaven.com/files/{}"
USER_AGENT = f"Synthesizer/{__version__} (+https://github.com/vai-bhav-m/vision-synthesizer)"
CREDIT = "Textures and HDRIs: Poly Haven (https://polyhaven.com), CC0. Powered by Poly Haven."

TEXTURES = [
    "brick_4", "brown_brick_02", "brushed_concrete_2", "climbing_wall", "coated_pine_02",
    "cobblestone_02", "concrete_pavers", "concrete_pavers_02", "concrete_tiles_02",
    "exterior_wall_cladding_03", "floor_klinkers_04", "gravel_road", "grey_plaster",
    "grey_plaster_02", "hexagonal_concrete_paving", "large_sandstone_blocks_01",
    "long_white_tiles", "medieval_blocks_02", "moss_wood", "olive_veneer", "painted_concrete",
    "pavement_05", "plastered_wall", "raw_plank_wall", "red_sand", "ribbed_corduroy",
    "roof_tiles", "rough_block_wall", "rough_plasterbrick_05", "rusty_painted_metal",
    "sandstone_brick_wall_01", "silver_oak_veneer_02", "square_brick_floor", "stone_pavers",
    "stony_dirt_path", "weathered_plank_siding", "wood_cabinet_worn_long", "wood_planks_dirt",
    "wood_textured_concrete", "worn_shutter",
]
HDRIS = [
    "abandoned_bakery", "abandoned_greenhouse", "blinds", "brown_photostudio_05", "cabin",
    "carpentry_shop_01", "concrete_tunnel_02", "ferndale_studio_06", "gym_01", "hospital_room",
    "hotel_room", "newman_locker_room", "old_depot", "parking_garage", "small_cave",
    "studio_kontrast_02", "trekker_monument", "wooden_studio_01", "wooden_studio_03",
    "wooden_studio_13",
]


def cache_dir() -> Path:
    """$SYNTH_STARTER_DIR, else $XDG_CACHE_HOME/synthesizer/starter, else ~/.cache/..."""
    if os.environ.get("SYNTH_STARTER_DIR"):
        return Path(os.environ["SYNTH_STARTER_DIR"]).expanduser()
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "synthesizer" / "starter"


def textures_dir() -> Path:
    return cache_dir() / "textures"


def hdris_dir() -> Path:
    return cache_dir() / "hdris"


def _get(url: str, tries: int = 5) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                wait = float(e.headers.get("Retry-After") or 2 ** attempt)
                time.sleep(min(wait, 60))
                continue
            raise
        except urllib.error.URLError:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"giving up on {url} after {tries} tries")


def _entry(asset: str, kind: str) -> dict:
    files = json.loads(_get(API.format(asset)))
    return files["Diffuse"]["2k"]["jpg"] if kind == "texture" else files["hdri"]["1k"]["hdr"]


def plan() -> list[tuple[str, str, Path]]:
    """(asset id, kind, destination) for every file in the pack."""
    return ([(a, "texture", textures_dir() / f"{a}.jpg") for a in TEXTURES]
            + [(a, "hdri", hdris_dir() / f"{a}.hdr") for a in HDRIS])


def missing() -> list[tuple[str, str, Path]]:
    return [p for p in plan() if not p[2].is_file()]


def fetch(progress=print) -> int:
    """Download what is missing (one file at a time, md5-checked). Returns files fetched."""
    todo = missing()
    for i, (asset, kind, dest) in enumerate(todo, 1):
        meta = _entry(asset, kind)
        data = _get(meta["url"])
        if hashlib.md5(data).hexdigest() != meta["md5"]:
            raise RuntimeError(f"checksum mismatch for {asset}; try again")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
        progress(f"[{i}/{len(todo)}] {kind} {asset} ({len(data) / 1e6:.1f} MB)")
    if todo:
        (cache_dir() / "CREDITS.txt").write_text(CREDIT + "\nAssets: " + ", ".join(TEXTURES + HDRIS) + "\n")
    return len(todo)
