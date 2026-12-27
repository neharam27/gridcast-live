import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

pytest.importorskip("lightgbm")

from gridcast import figures, schedule

ROOT = Path(__file__).parent.parent


def test_bars_are_as_long_as_their_values():
    cases = [
        {"name": name, **{key: [10.0 * (i + 1), 0, 0] for i, key in enumerate(figures.BARS)}}
        for name in figures.GROUPS
    ]
    svg = figures.charging(cases, figures.LIGHT)
    ET.fromstring(svg)
    bars = re.findall(r'data-value="([\d.]+)".*?d="M([\d.]+),\d+H([\d.]+)', svg)
    assert len(bars) == 6
    lengths = [(float(end) + 4 - float(start)) / float(value) for value, start, end in bars]
    assert lengths == pytest.approx([lengths[0]] * 6, abs=0.02)


def test_saved_chart_matches_the_saved_results(tmp_path):
    figures.save(schedule.load_setup(ROOT / "models" / "schedule.json")["cases"], tmp_path)
    for path in tmp_path.iterdir():
        assert path.read_bytes() == (ROOT / "docs" / path.name).read_bytes()


def slug(heading):
    kept = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return kept.replace(" ", "-")


def test_links_between_pages_lead_somewhere():
    pages = [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]
    anchors = {
        page.resolve(): {slug(h) for h in re.findall(r"^#+ (.+)$", page.read_text("utf-8"), re.M)}
        for page in pages
    }
    for page in pages:
        text = page.read_text(encoding="utf-8")
        links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'src(?:set)?="([^"]+)"', text)
        for link in links:
            if link.startswith("http"):
                continue
            name, _, anchor = link.partition("#")
            target = (page.parent / name).resolve() if name else page.resolve()
            assert target.exists(), f"{page.name}: {link}"
            assert not anchor or anchor in anchors[target], f"{page.name}: {link}"


def test_page_links_to_the_scoring_rules():
    html = (ROOT / "src/gridcast/pages/dashboard.html").read_text(encoding="utf-8")
    [name, anchor] = re.search(r"blob/main/([\w/.]+)#([\w-]+)", html).groups()
    headings = re.findall(r"^#+ (.+)$", (ROOT / name).read_text(encoding="utf-8"), re.M)
    assert anchor in {slug(h) for h in headings}
