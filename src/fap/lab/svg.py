"""Minimal SVG charts for the README: line charts with log axes, grouped bars, heat tables."""

from __future__ import annotations

import math

INK, SOFT, GRID = "#1d1d1f", "#6b6b6b", "#e7e7e7"
PALETTE = ("#2b4c7e", "#d9622b", "#1b8a7a", "#8a5cb8", "#b8860b", "#9aa5b1")
FONT = 'font-family="Inter, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"'


def doc(w: int, h: int, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" {FONT}>'
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>{"".join(body)}</svg>\n'
    )


def head(title: str, sub: str) -> list[str]:
    return [
        f'<text x="16" y="24" font-size="15" font-weight="600" fill="{INK}">{title}</text>',
        f'<text x="16" y="43" font-size="12" fill="{SOFT}">{sub}</text>',
    ]


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;")


def lines(
    title: str,
    sub: str,
    series: list[tuple[str, list[tuple[float, float | None]], bool]],
    x_log: bool,
    y_max: float,
    x_label: str,
    y_fmt,
    x_ticks: list[float],
    x_fmt,
    marks: list[tuple[float, str]] | None = None,
) -> str:
    """series: (label, points, dashed). Points with y None are skipped."""
    left, top, width, height = 64.0, 66.0, 600.0, 230.0
    xs = [p[0] for _, pts, _ in series for p in pts]
    x0, x1 = min(xs + x_ticks), max(xs + x_ticks)
    tx = (lambda v: math.log10(v)) if x_log else (lambda v: v)

    def sx(v: float) -> float:
        return left + (tx(v) - tx(x0)) / (tx(x1) - tx(x0)) * width

    def sy(v: float) -> float:
        return top + height - min(v, y_max) / y_max * height

    b = head(title, sub)
    for k in range(5):
        v = y_max * k / 4
        b.append(f'<line x1="{left}" y1="{sy(v):.1f}" x2="{left + width}" y2="{sy(v):.1f}" stroke="{GRID}"/>')
        b.append(
            f'<text x="{left - 8}" y="{sy(v) + 4:.1f}" font-size="11" fill="{SOFT}" text-anchor="end">{y_fmt(v)}</text>'
        )
    for v in x_ticks:
        b.append(
            f'<text x="{sx(v):.1f}" y="{top + height + 18}" font-size="11" fill="{SOFT}" text-anchor="middle">{x_fmt(v)}</text>'
        )
    b.append(
        f'<text x="{left + width / 2}" y="{top + height + 36}" font-size="11" fill="{SOFT}" text-anchor="middle">{x_label}</text>'
    )
    for v, lab in marks or []:
        b.append(
            f'<line x1="{sx(v):.1f}" y1="{top}" x2="{sx(v):.1f}" y2="{top + height}" stroke="{SOFT}" stroke-dasharray="3 3"/>'
        )
        b.append(f'<text x="{sx(v) + 4:.1f}" y="{top + 12}" font-size="11" fill="{SOFT}">{esc(lab)}</text>')
    for i, (_, pts, dashed) in enumerate(series):
        col = PALETTE[i % len(PALETTE)]
        pts = [(x, y) for x, y in pts if y is not None]
        if not pts:
            continue
        d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        b.append(f'<polyline points="{d}" fill="none" stroke="{col}" stroke-width="2"{dash} stroke-linejoin="round"/>')
    lx, ly = left, top + height + 56
    for i, (lab, _, dashed) in enumerate(series):
        col = PALETTE[i % len(PALETTE)]
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        b.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 16}" y2="{ly - 4}" stroke="{col}" stroke-width="2"{dash}/>')
        b.append(f'<text x="{lx + 22}" y="{ly}" font-size="12" fill="{INK}">{esc(lab)}</text>')
        lx += 30 + 6.6 * len(lab)
        if lx > left + width - 60:
            lx, ly = left, ly + 18
    return doc(720, int(ly + 14), b)


def bars(
    title: str,
    sub: str,
    groups: list[str],
    series: list[tuple[str, list[float]]],
    y_max: float,
    y_fmt,
    highlight: int | None = None,
) -> str:
    left, top, width, height = 64.0, 66.0, 620.0, 200.0
    gw = width / len(groups)
    bw = min(22.0, (gw - 12) / len(series))
    b = head(title, sub)
    for k in range(5):
        v = y_max * k / 4
        y = top + height - v / y_max * height
        b.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + width}" y2="{y:.1f}" stroke="{GRID}"/>')
        b.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" fill="{SOFT}" text-anchor="end">{y_fmt(v)}</text>'
        )
    for gi, g in enumerate(groups):
        x0 = left + gi * gw + (gw - bw * len(series)) / 2
        for si, (_, vals) in enumerate(series):
            v = vals[gi]
            h = max(1.5, min(v, y_max) / y_max * height)
            col = PALETTE[si % len(PALETTE)]
            b.append(
                f'<rect x="{x0 + si * bw:.1f}" y="{top + height - h:.1f}" width="{bw - 3:.1f}" height="{h:.1f}" rx="2" fill="{col}"/>'
            )
        weight = ' font-weight="600"' if highlight == gi else ""
        b.append(
            f'<text x="{left + gi * gw + gw / 2:.1f}" y="{top + height + 18}" font-size="11" fill="{INK}" text-anchor="middle"{weight}>{esc(g)}</text>'
        )
    lx = left
    for si, (lab, _) in enumerate(series):
        b.append(
            f'<rect x="{lx}" y="{top + height + 34}" width="12" height="12" rx="2" fill="{PALETTE[si % len(PALETTE)]}"/>'
        )
        b.append(f'<text x="{lx + 18}" y="{top + height + 44}" font-size="12" fill="{INK}">{esc(lab)}</text>')
        lx += 34 + 6.6 * len(lab)
    return doc(720, int(top + height + 58), b)


def heat(title: str, sub: str, rows: list[str], cols: list[str], vals: list[list[float]], fmt) -> str:
    left, top, cw, rh = 170.0, 76.0, 74.0, 30.0
    b = head(title, sub)
    for j, c in enumerate(cols):
        b.append(
            f'<text x="{left + j * cw + cw / 2:.1f}" y="{top - 10}" font-size="11" fill="{SOFT}" text-anchor="middle">{esc(c)}</text>'
        )
    for i, r in enumerate(rows):
        b.append(
            f'<text x="{left - 10}" y="{top + i * rh + 19:.1f}" font-size="12" fill="{INK}" text-anchor="end">{esc(r)}</text>'
        )
        for j, v in enumerate(vals[i]):
            t = max(0.0, min(1.0, v))
            col = f"rgb({int(255 - 38 * t)},{int(255 - 160 * t)},{int(255 - 200 * t)})"
            ink = "#ffffff" if t > 0.6 else INK
            b.append(
                f'<rect x="{left + j * cw + 1:.1f}" y="{top + i * rh + 1:.1f}" width="{cw - 2}" height="{rh - 2}" rx="2" fill="{col}"/>'
            )
            b.append(
                f'<text x="{left + j * cw + cw / 2:.1f}" y="{top + i * rh + 19:.1f}" font-size="12" fill="{ink}" text-anchor="middle">{fmt(v)}</text>'
            )
    return doc(int(left + cw * len(cols) + 30), int(top + rh * len(rows) + 16), b)
