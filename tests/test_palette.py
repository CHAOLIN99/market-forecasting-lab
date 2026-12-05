"""The research dashboard keeps its own copy of the Candle Compass palette (no build step,
no cross-imports); both copies must define the same colours."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKEN = re.compile(r"(--palette-[a-z0-9-]+)\s*:\s*(#[0-9A-Fa-f]{6})\s*;")


def _palette(path: Path) -> dict[str, str]:
    return {name: value.upper() for name, value in TOKEN.findall(path.read_text())}


def test_dashboard_palette_matches_site_palette():
    site = _palette(ROOT / "web" / "src" / "palette.css")
    dashboard = _palette(ROOT / "css" / "palette.css")
    assert site == dashboard


def test_base_palette_is_the_chosen_one():
    site = _palette(ROOT / "web" / "src" / "palette.css")
    assert {k: site[k] for k in ("--palette-sage", "--palette-sand", "--palette-linen", "--palette-ivory")} == {
        "--palette-sage": "#5D866C",
        "--palette-sand": "#C2A68C",
        "--palette-linen": "#E6D8C3",
        "--palette-ivory": "#F5F5F0",
    }
