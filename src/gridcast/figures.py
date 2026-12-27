"""The README's chart, drawn from the saved results so that the two always agree."""

from pathlib import Path
from xml.sax.saxutils import escape

LIGHT = {"surface": "#ffffff", "ink": "#191919", "muted": "#666666"}
LIGHT |= {"axis": "#c2c2c2", "ours": "#00b894", "other": "#a3a3a3"}
DARK = {"surface": "#0d1117", "ink": "#efefef", "muted": "#9c9c9c"}
DARK |= {"axis": "#474747", "ours": "#00a888", "other": "#707070"}
WIDTH, LEFT, RIGHT, TOP = 760, 190, 60, 74
BAR, GAP, GROUP = 22, 4, 40
LIMIT = 50  # percent, at the right edge of the plot
SUBTITLE = (
    "Cut in CO2 against charging right away. 4 hours of charging, tested February 2025 to June 2026"
)
GROUPS = {
    "overnight, 4 hours": "One night: plugged in 6 pm, ready 7 am",
    "a day and a half, 4 hours": "Two nights to choose from: ready 6 am, two days later",
}
BARS = {
    "timer_against_right_away": ("Timer", "other"),
    "against_right_away": ("GridCast's forecast", "ours"),
    "best_against_right_away": ("Best possible", "other"),
}


def charging(cases: list[dict], colors: dict[str, str]) -> str:
    """Carbon cut by each way of choosing the hours, as an SVG."""
    found = {case["name"]: case for case in cases}

    def x(value: float) -> float:
        return LEFT + value / LIMIT * (WIDTH - LEFT - RIGHT)

    def text(x: float, y: float, words: str, color: str = "ink", **more) -> str:
        extra = "".join(f' {name.replace("_", "-")}="{value}"' for name, value in more.items())
        return f'<text x="{x:.1f}" y="{y:.1f}" fill="{colors[color]}"{extra}>{escape(words)}</text>'

    # Every bar carries its value, so there is no scale or grid, only the baseline.
    height = TOP + len(GROUPS) * (3 * (BAR + GAP) + GROUP) - 10
    base = f'x1="{LEFT}" x2="{LEFT}" y1="{TOP - 6}" y2="{height - 4}"'
    marks = [f'<line {base} stroke="{colors["axis"]}"/>']
    y = TOP
    for name, title in GROUPS.items():
        marks.append(text(LEFT + 8, y + 14, title, font_weight=600))
        y += 24
        for key, (label, color) in BARS.items():
            value, end = found[name][key][0], x(found[name][key][0])
            middle = y + BAR / 2 + 5
            weight = 600 if color == "ours" else 400
            marks.append(text(LEFT - 10, middle, label, text_anchor="end", font_weight=weight))
            # Square at the baseline, rounded at the end.
            marks.append(
                f'<path data-value="{value}" fill="{colors[color]}" '
                f'd="M{x(0):.1f},{y}H{end - 4:.1f}q4,0 4,4v{BAR - 8}q0,4 -4,4H{x(0):.1f}Z"/>'
            )
            marks.append(text(end + 8, middle, f"{value:.0f}%", font_weight=weight))
            y += BAR + GAP
        y += GROUP - 24
    summary = "; ".join(
        f"{title}: " + ", ".join(f"{BARS[k][0]} {found[name][k][0]:.0f}%" for k in BARS)
        for name, title in GROUPS.items()
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
        f'height="{height}" role="img" font-size="14" '
        'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">\n'
        f"<title>{escape(summary)}</title>\n"
        f'<rect width="{WIDTH}" height="{height}" fill="{colors["surface"]}"/>\n'
        + text(
            0, 20, "How much carbon does choosing the hours save?", font_size=18, font_weight=600
        )
        + "\n"
        + text(
            0,
            42,
            SUBTITLE,
            "muted",
        )
        + "\n"
        + "\n".join(marks)
        + "\n</svg>\n"
    )


def save(cases: list[dict], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, colors in (("light", LIGHT), ("dark", DARK)):
        path = folder / f"charging-{name}.svg"
        path.write_text(charging(cases, colors), encoding="utf-8", newline="\n")
