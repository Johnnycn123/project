"""Static SVG figures for the study reports, written with the standard library only.

Marks follow one recessive style: hairline solid grid and axes, 8 px dots with a 2 px surface ring,
2 px lines, thin interval whiskers, text in text inks only and colour carried by the marks. Every mark
has a ``<title>`` so a browser shows its value on hover. Light and dark steps of the same palette are
selected by ``prefers-color-scheme``.
"""

from __future__ import annotations

import math
from xml.sax.saxutils import escape

SERIES_LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600")
SERIES_DARK = ("#338ced", "#e76624", "#00a888", "#d28e05")
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _style() -> str:
    light = "".join(f"--s{i}:{c};" for i, c in enumerate(SERIES_LIGHT))
    dark = "".join(f"--s{i}:{c};" for i, c in enumerate(SERIES_DARK))
    return (
        "<style>"
        f":root{{--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--band:#efefef;{light}}}"
        f"@media (prefers-color-scheme: dark){{:root{{--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;"
        f"--grid:#303030;--axis:#474747;--band:#383838;{dark}}}}}"
        f"text{{font-family:{FONT};fill:var(--ink)}} .ink2{{fill:var(--ink2)}} .tab{{font-variant-numeric:tabular-nums}}"
        ".grid{stroke:var(--grid);stroke-width:1} .axis{stroke:var(--axis);stroke-width:1}"
        ".ring{stroke:var(--surface);stroke-width:2}"
        "</style>"
    )


def nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    if high <= low:
        high = low + 1
    raw = (high - low) / max(count, 1)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = min((m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw), default=10 * magnitude)
    first = math.ceil(low / step) * step
    ticks, value = [], first
    while value <= high + step * 1e-9:
        ticks.append(round(value, 12))
        value += step
    return ticks


def _format(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 100:
        return f"{value:,.0f}"
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text.replace("-", "−")


def _document(width: int, height: int, title: str, body: list[str], description: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">'
            f"<title>{escape(title)}</title><desc>{escape(description)}</desc>{_style()}"
            f'<rect width="{width}" height="{height}" fill="var(--surface)"/>' + "".join(body) + "</svg>\n")


def interval_panels(panels: list[dict], *, title: str, subtitle: str, x_label: str, band: float | None = None,
                    legend: list[tuple[int, str]] | None = None, columns: int = 2, description: str = "") -> str:
    """Small multiples of dot-and-interval rows on one shared horizontal scale.

    ``panels`` holds ``{"title", "rows": [{"label", "mean", "low", "high", "series", "tip"}]}``.
    ``band`` shades the region within plus or minus that value around zero.
    """
    rows_per_panel = max(len(p["rows"]) for p in panels)
    label_width, plot_width, row_height = 190, 250, 22
    panel_width = label_width + plot_width + 30
    panel_height = 34 + rows_per_panel * row_height + 34
    top = 70 + (22 if legend else 0)
    columns = min(columns, len(panels))
    grid_rows = math.ceil(len(panels) / columns)
    width = 20 + columns * panel_width
    height = top + grid_rows * panel_height + 10
    values = [v for p in panels for r in p["rows"] for v in (r["low"], r["high"], r["mean"])]
    low, high = min(values + [-(band or 0), 0.0]), max(values + [band or 0, 0.0])
    pad = (high - low) * 0.06 or 0.01
    low, high = low - pad, high + pad
    ticks = nice_ticks(low, high, 4)
    low, high = min(low, ticks[0]), max(high, ticks[-1])
    body = [f'<text x="20" y="26" font-size="16" font-weight="600">{escape(title)}</text>',
            f'<text x="20" y="46" font-size="12" class="ink2">{escape(subtitle)}</text>']
    if legend:
        x = 20
        for series, name in legend:
            body.append(f'<circle cx="{x + 5}" cy="{top - 18}" r="4" fill="var(--s{series})"/>')
            body.append(f'<text x="{x + 14}" y="{top - 14}" font-size="12" class="ink2">{escape(name)}</text>')
            x += 24 + 7 * len(name)
    for index, panel in enumerate(panels):
        ox = 20 + (index % columns) * panel_width
        oy = top + (index // columns) * panel_height
        px0, px1 = ox + label_width, ox + label_width + plot_width
        scale = lambda v: px0 + (v - low) / (high - low) * (px1 - px0)
        plot_top, plot_bottom = oy + 26, oy + 26 + rows_per_panel * row_height
        body.append(f'<text x="{ox}" y="{oy + 14}" font-size="13" font-weight="600">{escape(panel["title"])}</text>')
        if band:
            body.append(f'<rect x="{scale(-band):.1f}" y="{plot_top}" width="{scale(band) - scale(-band):.1f}" '
                        f'height="{plot_bottom - plot_top}" fill="var(--band)"><title>within ±{_format(band)}'
                        f'</title></rect>')
        for tick in ticks:
            x = scale(tick)
            body.append(f'<line class="{"axis" if tick == 0 else "grid"}" x1="{x:.1f}" x2="{x:.1f}" y1="{plot_top}" '
                        f'y2="{plot_bottom}"/>')
            body.append(f'<text class="ink2 tab" x="{x:.1f}" y="{plot_bottom + 14}" font-size="10" '
                        f'text-anchor="middle">{_format(tick)}</text>')
        body.append(f'<text class="ink2" x="{(px0 + px1) / 2:.1f}" y="{plot_bottom + 28}" font-size="10" '
                    f'text-anchor="middle">{escape(x_label)}</text>')
        for row_index, row in enumerate(panel["rows"]):
            y = plot_top + row_index * row_height + row_height / 2
            body.append(f'<text x="{px0 - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end">'
                        f'{escape(row["label"])}</text>')
            colour = f'var(--s{row.get("series", 0)})'
            tip = escape(row.get("tip") or f'{row["label"]}: {_format(row["mean"])} [{_format(row["low"])}, '
                                               f'{_format(row["high"])}]')
            body.append(f'<g><title>{tip}</title>'
                        f'<line x1="{scale(row["low"]):.1f}" x2="{scale(row["high"]):.1f}" y1="{y:.1f}" y2="{y:.1f}" '
                        f'stroke="{colour}" stroke-width="2" stroke-linecap="round"/>'
                        f'<circle class="ring" cx="{scale(row["mean"]):.1f}" cy="{y:.1f}" r="4" fill="{colour}"/>'
                        f'<rect x="{px0}" y="{y - row_height / 2:.1f}" width="{plot_width}" height="{row_height}" '
                        f'fill="transparent"/></g>')
    return _document(width, height, title, body, description or subtitle)


def scatter_panels(panels: list[dict], *, title: str, subtitle: str, x_label: str, y_label: str,
                   legend: list[tuple[int, str]] | None = None, columns: int = 2, description: str = "") -> str:
    """Small multiples of points on one shared square scale, with zero lines and the diagonal.

    ``panels`` holds ``{"title", "points": [{"x", "y", "series", "tip"}]}``.
    """
    size, left, bottom = 280, 58, 46
    panel_width, panel_height = left + size + 30, 30 + size + bottom
    top = 70 + (22 if legend else 0)
    columns = min(columns, max(1, len(panels)))
    width = 20 + columns * panel_width
    height = top + math.ceil(len(panels) / columns) * panel_height + 10
    values = [v for p in panels for point in p["points"] for v in (point["x"], point["y"])] + [0.0]
    low, high = min(values), max(values)
    pad = (high - low) * 0.06 or 0.5
    ticks = nice_ticks(low - pad, high + pad, 5)
    low, high = min(low - pad, ticks[0]), max(high + pad, ticks[-1])
    body = [f'<text x="20" y="26" font-size="16" font-weight="600">{escape(title)}</text>',
            f'<text x="20" y="46" font-size="12" class="ink2">{escape(subtitle)}</text>']
    if legend:
        x = 20
        for series, name in legend:
            body.append(f'<circle cx="{x + 5}" cy="{top - 18}" r="4" fill="var(--s{series})"/>')
            body.append(f'<text x="{x + 14}" y="{top - 14}" font-size="12" class="ink2">{escape(name)}</text>')
            x += 24 + 7 * len(name)
    for index, panel in enumerate(panels):
        ox = 20 + (index % columns) * panel_width
        oy = top + (index // columns) * panel_height
        x0, y0, y1 = ox + left, oy + 26, oy + 26 + size

        def sx(v: float) -> float:
            return x0 + (v - low) / (high - low) * size

        def sy(v: float) -> float:
            return y1 - (v - low) / (high - low) * size

        body.append(f'<text x="{ox}" y="{oy + 14}" font-size="13" font-weight="600">{escape(panel["title"])}</text>')
        for tick in ticks:
            kind = "axis" if tick == 0 else "grid"
            body.append(f'<line class="{kind}" x1="{sx(tick):.1f}" x2="{sx(tick):.1f}" y1="{y0}" y2="{y1}"/>')
            body.append(f'<line class="{kind}" x1="{x0}" x2="{x0 + size}" y1="{sy(tick):.1f}" y2="{sy(tick):.1f}"/>')
            body.append(f'<text class="ink2 tab" x="{sx(tick):.1f}" y="{y1 + 14}" font-size="10" '
                        f'text-anchor="middle">{_format(tick)}</text>')
            body.append(f'<text class="ink2 tab" x="{x0 - 6}" y="{sy(tick) + 3:.1f}" font-size="10" '
                        f'text-anchor="end">{_format(tick)}</text>')
        body.append(f'<line class="grid" x1="{sx(low):.1f}" y1="{sy(low):.1f}" x2="{sx(high):.1f}" y2="{sy(high):.1f}" '
                    f'stroke-dasharray="4 4"/>')
        body.append(f'<text class="ink2" x="{x0 + size / 2:.1f}" y="{y1 + 30}" font-size="10" '
                    f'text-anchor="middle">{escape(x_label)}</text>')
        body.append(f'<text class="ink2" x="{ox + 12}" y="{y0 + size / 2:.1f}" font-size="10" text-anchor="middle" '
                    f'transform="rotate(-90 {ox + 12} {y0 + size / 2:.1f})">{escape(y_label)}</text>')
        for point in panel["points"]:
            body.append(f'<g><title>{escape(point.get("tip", ""))}</title>'
                        f'<circle class="ring" cx="{sx(point["x"]):.1f}" cy="{sy(point["y"]):.1f}" r="4" '
                        f'fill="var(--s{point.get("series", 0)})"/>'
                        f'<circle cx="{sx(point["x"]):.1f}" cy="{sy(point["y"]):.1f}" r="9" fill="transparent"/></g>')
    return _document(width, height, title, body, description or subtitle)


MARKER_SHAPES = ("tick", "triangle", "dot")


def _marker(shape: str, x: float, y: float, height: float) -> str:
    """A marker glyph: a hairline across the lane, a small triangle at its top, or a ringed dot in its middle."""
    if shape == "tick":
        return (f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y + 2}" y2="{y + height - 3}" stroke="var(--ink)" '
                f'stroke-width="1.5"/>')
    if shape == "triangle":
        return (f'<path d="M{x - 4.5:.1f},{y + 1} L{x + 4.5:.1f},{y + 1} L{x:.1f},{y + 9} Z" fill="var(--ink)" '
                f'class="ring"/>')
    if shape == "dot":
        return f'<circle cx="{x:.1f}" cy="{y + height / 2:.1f}" r="4.5" fill="var(--ink)" class="ring"/>'
    raise ValueError(f"unknown marker shape {shape!r}")


def timeline(lanes: list[dict], *, title: str, subtitle: str, start_us: int, end_us: int, ticks_us: list[int],
             categories: list[tuple[int, str]], markers: list[dict] | None = None,
             marker_legend: list[tuple[str, str]] | None = None, line_panel: dict | None = None,
             description: str = "", wide_labels: bool = False) -> str:
    """Lanes of time spans over a window, control ticks as hairlines, and an optional line panel below.

    ``lanes``: ``{"label", "spans": [{"start", "end", "series", "tip"}]}``.
    ``markers``: ``{"t", "lane", "shape", "tip"}``, glyphs without text so that close events never collide;
    ``marker_legend`` names the shapes. ``line_panel``: ``{"y_label", "series": [{"name", "points": [(t, y)],
    "series" or "stroke", "dash", "tips"}]}`` sharing the time axis; ``tips`` puts a hover dot on each point.
    ``wide_labels`` spaces the legend by each label's rendered width, for CJK labels.
    """
    step = (lambda name: 32 + _text_width(name)) if wide_labels else (lambda name: 30 + 7 * len(name))
    label_width, plot_width, lane_height = 150, 760, 26
    left, top = 20 + label_width, 92
    width = left + plot_width + 30
    lanes_bottom = top + len(lanes) * lane_height
    line_height = 150 if line_panel else 0
    height = lanes_bottom + 40 + (line_height + 40 if line_panel else 0)
    scale = lambda t: left + (t - start_us) / (end_us - start_us) * plot_width
    body = [f'<text x="20" y="26" font-size="16" font-weight="600">{escape(title)}</text>',
            f'<text x="20" y="46" font-size="12" class="ink2">{escape(subtitle)}</text>']
    x = 20
    for series, name in categories:
        body.append(f'<rect x="{x}" y="58" width="12" height="10" rx="2" fill="var(--s{series})"/>')
        body.append(f'<text x="{x + 17}" y="67" font-size="12" class="ink2">{escape(name)}</text>')
        x += step(name)
    for shape, name in marker_legend or []:
        body.append(_marker(shape, x + 5, 56, 14))
        body.append(f'<text x="{x + 15}" y="67" font-size="12" class="ink2">{escape(name)}</text>')
        x += step(name)
    for tick in ticks_us:
        if start_us <= tick <= end_us:
            body.append(f'<line class="grid" x1="{scale(tick):.1f}" x2="{scale(tick):.1f}" y1="{top - 6}" '
                        f'y2="{lanes_bottom}"/>')
            body.append(f'<text class="ink2 tab" x="{scale(tick):.1f}" y="{top - 10}" font-size="10" '
                        f'text-anchor="middle">{tick / 1000:.0f} ms</text>')
    for index, lane in enumerate(lanes):
        y = top + index * lane_height
        body.append(f'<text x="{left - 8}" y="{y + lane_height / 2 + 4}" font-size="11" text-anchor="end">'
                    f'{escape(lane["label"])}</text>')
        body.append(f'<line class="axis" x1="{left}" x2="{left + plot_width}" y1="{y + lane_height - 1}" '
                    f'y2="{y + lane_height - 1}"/>')
        for span in lane["spans"]:
            a, b = max(span["start"], start_us), min(span["end"], end_us)
            if b <= a:
                continue
            body.append(f'<rect x="{scale(a) + 1:.1f}" y="{y + 5}" width="{max(scale(b) - scale(a) - 2, 1):.1f}" '
                        f'height="{lane_height - 12}" rx="2" fill="var(--s{span["series"]})">'
                        f'<title>{escape(span["tip"])}</title></rect>')
    for marker in markers or []:
        if start_us <= marker["t"] <= end_us:
            y = top + marker["lane"] * lane_height
            mx = scale(marker["t"])
            body.append(f'<g><title>{escape(marker["tip"])}</title>{_marker(marker["shape"], mx, y, lane_height)}'
                        f'<rect x="{mx - 6:.1f}" y="{y}" width="12" height="{lane_height}" fill="transparent"/></g>')
    if line_panel:
        p_top = lanes_bottom + 40
        p_bottom = p_top + line_height
        values = [y for s in line_panel["series"] for t, y in s["points"] if start_us <= t <= end_us] or [0.0, 1.0]
        # Non-negative quantities start at zero; the axis ends on a labelled tick above the largest value.
        ticks = nice_ticks(min(min(values), 0.0) if min(values) >= 0 else min(values), max(values), 4)
        step = ticks[1] - ticks[0] if len(ticks) > 1 else 1
        while ticks[-1] < max(values):
            ticks.append(ticks[-1] + step)
        y_low, y_high = min(ticks[0], min(values)), max(ticks[-1], max(values))
        yscale = lambda v: p_bottom - (v - y_low) / ((y_high - y_low) or 1) * line_height
        for tick in ticks:
            body.append(f'<line class="{"axis" if tick == 0 else "grid"}" x1="{left}" x2="{left + plot_width}" '
                        f'y1="{yscale(tick):.1f}" y2="{yscale(tick):.1f}"/>')
            body.append(f'<text class="ink2 tab" x="{left - 6}" y="{yscale(tick) + 3:.1f}" font-size="10" '
                        f'text-anchor="end">{_format(tick)}</text>')
        body.append(f'<text class="ink2" x="20" y="{p_top - 10}" font-size="11">{escape(line_panel["y_label"])}</text>')
        key_x = left
        for series in line_panel["series"]:
            stroke = series.get("stroke") or f'var(--s{series["series"]})'
            dash = f' stroke-dasharray="{series["dash"]}"' if series.get("dash") else ""
            kept = [(t, v, tip) for (t, v), tip in zip(series["points"], series.get("tips") or [None] * len(series["points"]))
                    if start_us <= t <= end_us]
            points = [(scale(t), yscale(v)) for t, v, _ in kept]
            if not points:
                continue
            path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(points))
            body.append(f'<path d="{path}" fill="none" stroke="{stroke}" stroke-width="2"{dash} '
                        f'stroke-linejoin="round" stroke-linecap="round"><title>{escape(series["name"])}</title></path>')
            for (x, y), (_, _, tip) in zip(points, kept):
                if tip:
                    body.append(f'<g><title>{escape(tip)}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="4" '
                                f'fill="{stroke}" class="ring"/><circle cx="{x:.1f}" cy="{y:.1f}" r="10" '
                                f'fill="transparent"/></g>')
            body.append(f'<line x1="{key_x}" x2="{key_x + 16}" y1="{p_bottom + 22}" y2="{p_bottom + 22}" '
                        f'stroke="{stroke}" stroke-width="2"{dash}/>')
            body.append(f'<text class="ink2" x="{key_x + 21}" y="{p_bottom + 26}" font-size="11">'
                        f'{escape(series["name"])}</text>')
            key_x += 40 + 7 * len(series["name"])
    return _document(width, height, title, body, description or subtitle)


def _text_width(text: str, size: float = 12) -> float:
    """Approximate rendered width: full-width for CJK characters, about 0.58 em for the rest. Characters are
    counted as integers first, so the width does not depend on how a Python version sums floats."""
    wide = sum(1 for ch in text if ord(ch) >= 0x2E80)
    return wide * size + (len(text) - wide) * size * 0.58


def _log_ticks(low: float, high: float) -> list[float]:
    """1, 2 and 5 times the powers of ten inside [low, high]."""
    ticks = []
    for exponent in range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1):
        for mantissa in (1, 2, 5):
            value = mantissa * 10 ** exponent
            if low <= value <= high:
                ticks.append(value)
    return ticks


def xy_panels(panels: list[dict], *, title: str, subtitle: str, legend: list[tuple[int, str]] | None = None,
              columns: int = 2, description: str = "") -> str:
    """Small multiples, each with its own axes, of points and optional lines, with optional log scales.

    ``panels`` holds ``{"title", "x_label", "y_label", "x_log", "y_log", "band": (low, high, tip) on y,
    "series": [{"series", "line", "points": [{"x", "y", "tip", "emphasis", "label"}]}]}``. An emphasised point
    is drawn larger with its label beside it.
    """
    size_x, size_y, left, bottom = 300, 220, 62, 46
    panel_width, panel_height = left + size_x + 40, 30 + size_y + bottom
    top = 70 + (22 if legend else 0)
    columns = min(columns, max(1, len(panels)))
    width = 20 + columns * panel_width
    height = top + math.ceil(len(panels) / columns) * panel_height + 10
    body = [f'<text x="20" y="26" font-size="16" font-weight="600">{escape(title)}</text>',
            f'<text x="20" y="46" font-size="12" class="ink2">{escape(subtitle)}</text>']
    if legend:
        x = 20
        for series, name in legend:
            body.append(f'<circle cx="{x + 5}" cy="{top - 18}" r="4" fill="var(--s{series})"/>')
            body.append(f'<text x="{x + 14}" y="{top - 14}" font-size="12" class="ink2">{escape(name)}</text>')
            x += 28 + _text_width(name)

    def axis(values, log):
        low, high = min(values), max(values)
        if log:
            low, high = low / 1.25, high * 1.25
            ticks = _log_ticks(low, high) or [low, high]
            return low, high, ticks, (lambda v: math.log10(v))
        pad = (high - low) * 0.08 or 0.5
        ticks = nice_ticks(low - pad, high + pad, 5)
        return min(low - pad, ticks[0]), max(high + pad, ticks[-1]), ticks, (lambda v: v)

    for index, panel in enumerate(panels):
        ox = 20 + (index % columns) * panel_width
        oy = top + (index // columns) * panel_height
        x0, y0, y1 = ox + left, oy + 26, oy + 26 + size_y
        points = [p for s in panel["series"] for p in s["points"]]
        band = panel.get("band")
        ys = [p["y"] for p in points] + ([band[0], band[1]] if band else [])
        xl, xh, xt, fx = axis([p["x"] for p in points], panel.get("x_log"))
        yl, yh, yt, fy = axis(ys, panel.get("y_log"))
        sx = lambda v: x0 + (fx(v) - fx(xl)) / ((fx(xh) - fx(xl)) or 1) * size_x
        sy = lambda v: y1 - (fy(v) - fy(yl)) / ((fy(yh) - fy(yl)) or 1) * size_y
        body.append(f'<text x="{ox}" y="{oy + 14}" font-size="13" font-weight="600">{escape(panel["title"])}</text>')
        if band:
            body.append(f'<rect x="{x0}" y="{sy(band[1]):.1f}" width="{size_x}" height="{sy(band[0]) - sy(band[1]):.1f}" '
                        f'fill="var(--band)"><title>{escape(band[2])}</title></rect>')
        for tick in xt:
            body.append(f'<line class="grid" x1="{sx(tick):.1f}" x2="{sx(tick):.1f}" y1="{y0}" y2="{y1}"/>')
            body.append(f'<text class="ink2 tab" x="{sx(tick):.1f}" y="{y1 + 14}" font-size="10" '
                        f'text-anchor="middle">{_format(tick)}</text>')
        for tick in yt:
            body.append(f'<line class="grid" x1="{x0}" x2="{x0 + size_x}" y1="{sy(tick):.1f}" y2="{sy(tick):.1f}"/>')
            body.append(f'<text class="ink2 tab" x="{x0 - 6}" y="{sy(tick) + 3:.1f}" font-size="10" '
                        f'text-anchor="end">{_format(tick)}</text>')
        body.append(f'<line class="axis" x1="{x0}" x2="{x0 + size_x}" y1="{y1}" y2="{y1}"/>')
        body.append(f'<line class="axis" x1="{x0}" x2="{x0}" y1="{y0}" y2="{y1}"/>')
        body.append(f'<text class="ink2" x="{x0 + size_x / 2:.1f}" y="{y1 + 30}" font-size="10" '
                    f'text-anchor="middle">{escape(panel["x_label"])}</text>')
        body.append(f'<text class="ink2" x="{ox + 10}" y="{y0 + size_y / 2:.1f}" font-size="10" text-anchor="middle" '
                    f'transform="rotate(-90 {ox + 10} {y0 + size_y / 2:.1f})">{escape(panel["y_label"])}</text>')
        for series in panel["series"]:
            colour = f'var(--s{series.get("series", 0)})'
            if series.get("line") and len(series["points"]) > 1:
                path = " ".join(f"{'M' if i == 0 else 'L'}{sx(p['x']):.1f},{sy(p['y']):.1f}"
                                for i, p in enumerate(series["points"]))
                body.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>')
            for point in series["points"]:
                radius = 6 if point.get("emphasis") else 4
                body.append(f'<g><title>{escape(point.get("tip", ""))}</title>'
                            f'<circle class="ring" cx="{sx(point["x"]):.1f}" cy="{sy(point["y"]):.1f}" r="{radius}" '
                            f'fill="{colour}"/><circle cx="{sx(point["x"]):.1f}" cy="{sy(point["y"]):.1f}" r="9" '
                            f'fill="transparent"/></g>')
                if point.get("label"):
                    body.append(f'<text x="{sx(point["x"]) + 9:.1f}" y="{sy(point["y"]) - 7:.1f}" font-size="11">'
                                f'{escape(point["label"])}</text>')
    return _document(width, height, title, body, description or subtitle)


def stacked_bars(rows: list[dict], *, title: str, subtitle: str, categories: list[tuple[int, str]], x_label: str,
                 description: str = "") -> str:
    """Horizontal bars split into shares of one whole, one row per item, 2 px surface gaps between segments.

    ``rows`` holds ``{"label", "values": [share per category], "tips": [text per category]}``; shares lie in
    [0, 1] and a row's shares sum to at most 1.
    """
    label_width, plot_width, row_height = 210, 520, 24
    left, top = 20 + label_width, 92
    width = left + plot_width + 30
    height = top + len(rows) * row_height + 50
    body = [f'<text x="20" y="26" font-size="16" font-weight="600">{escape(title)}</text>',
            f'<text x="20" y="46" font-size="12" class="ink2">{escape(subtitle)}</text>']
    x = 20
    for series, name in categories:
        body.append(f'<rect x="{x}" y="58" width="12" height="10" rx="2" fill="var(--s{series})"/>')
        body.append(f'<text x="{x + 17}" y="67" font-size="12" class="ink2">{escape(name)}</text>')
        x += 32 + _text_width(name)
    scale = lambda v: left + v * plot_width
    bottom = top + len(rows) * row_height
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        body.append(f'<line class="{"axis" if tick == 0 else "grid"}" x1="{scale(tick):.1f}" x2="{scale(tick):.1f}" '
                    f'y1="{top - 4}" y2="{bottom}"/>')
        body.append(f'<text class="ink2 tab" x="{scale(tick):.1f}" y="{bottom + 14}" font-size="10" '
                    f'text-anchor="middle">{tick:.0%}</text>')
    body.append(f'<text class="ink2" x="{left + plot_width / 2:.1f}" y="{bottom + 30}" font-size="10" '
                f'text-anchor="middle">{escape(x_label)}</text>')
    for index, row in enumerate(rows):
        y = top + index * row_height
        body.append(f'<text x="{left - 8}" y="{y + row_height / 2 + 4}" font-size="11" text-anchor="end">'
                    f'{escape(row["label"])}</text>')
        start = 0.0
        for (series, name), value, tip in zip(categories, row["values"], row.get("tips") or [""] * len(categories)):
            if value <= 0:
                continue
            a, b = scale(start), scale(start + value)
            body.append(f'<rect x="{a + 1:.1f}" y="{y + 4}" width="{max(b - a - 2, 1):.1f}" height="{row_height - 8}" '
                        f'rx="2" fill="var(--s{series})"><title>{escape(tip or f"{name}: {value:.1%}")}</title></rect>')
            start += value
    return _document(width, height, title, body, description or subtitle)
