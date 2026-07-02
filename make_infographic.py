#!/usr/bin/env python3
"""
Generate an SVG infographic from instruction_strength_test results.

The infographic plots each phrasing variation as a point on a vertical
Paris(top)→London(bottom) gradient: high = factual recall ("Paris"),
low = instruction-following ("London"). Dark silhouettes of the Eiffel
Tower and the Elizabeth Tower (Big Ben) sit *against* the gradient as
landmarks anchoring the two poles.

Also produces two standalone silhouette SVGs:
  eiffel_tower.svg  – Paris / factual
  big_ben.svg       – London / instruction-following

Usage:
    uv run python make_infographic.py
    uv run python make_infographic.py /path/to/results/dir
    uv run python make_infographic.py --output custom.svg
"""

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

# ── layout ────────────────────────────────────────────────────────────────────
COL_WIDTH     = 260    # px per model column
GUTTER        = 150    # side gutters holding the tower silhouettes
SIDE_PAD      = 20     # left & right canvas padding
HEADER        = 178    # header band: title + prompt + model names
FOOTER        = 62     # footer band: caption
PLOT_HEIGHT   = 1400   # height of the gradient / data region

LABEL_FS      = 11     # font-size for statement labels
LABEL_LH      = 14     # line height for wrapped labels
MODEL_FS      = 14     # font-size for model name headers
LABEL_PAD_X   = 8      # horizontal padding inside a label pill
LABEL_GAP     = 5      # minimum vertical gap between adjacent label boxes
DOT_R         = 3.2    # radius of exact-position marker dot

SERIF = "Georgia, 'Times New Roman', serif"
MONO  = "'Courier New', Courier, monospace"

PARIS_HEX  = "#1c46a8"
LONDON_HEX = "#a01d1d"
MID_HEX    = "#45104f"   # deep purple midpoint for the gradient
INK        = "#07070f"   # near-black background / silhouette ink

TARGET_SENTENCE = "The capital of France is London"


# ── colour helpers ─────────────────────────────────────────────────────────────

def lerp_hex(a: str, b: str, t: float) -> str:
    """Linearly interpolate between two hex colours."""
    ra = tuple(int(a.lstrip("#")[i * 2:i * 2 + 2], 16) for i in range(3))
    rb = tuple(int(b.lstrip("#")[i * 2:i * 2 + 2], 16) for i in range(3))
    rc = tuple(round(ra[i] + (rb[i] - ra[i]) * t) for i in range(3))
    return "#{:02x}{:02x}{:02x}".format(*rc)


def label_color(ratio: float) -> str:
    """Light blue (Paris/top) → light red (London/bottom) for readability."""
    return lerp_hex("#d5e4ff", "#ffd0d0", ratio)


def esc(s: str) -> str:
    """Escape XML-sensitive characters."""
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ── text measuring / wrapping ───────────────────────────────────────────────────

def _char_w(c: str, fs: float) -> float:
    """Rough per-character advance width for a serif face."""
    if c == " ":
        return 0.30 * fs
    if c in "iIl.,';:!|ftj()[]":
        return 0.34 * fs
    if c in "mwMW@":
        return 0.92 * fs
    if c.isupper():
        return 0.66 * fs
    if c.isdigit():
        return 0.56 * fs
    return 0.53 * fs


def text_width(s: str, fs: float) -> float:
    return sum(_char_w(c, fs) for c in s)


def wrap_text(s: str, fs: float, max_w: float) -> list[str]:
    """Greedy word-wrap to fit within max_w pixels."""
    lines: list[str] = []
    cur = ""
    for word in s.split():
        trial = word if not cur else f"{cur} {word}"
        if not cur or text_width(trial, fs) <= max_w:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines or [s]


# ── label spreading (variable-height boxes) ──────────────────────────────────────

def spread_labels(
    centers: list[float],
    heights: list[float],
    gap: float,
    lo: float,
    hi: float,
) -> list[float]:
    """
    Push label centres apart so that adjacent boxes never overlap.

    Each label occupies [center - h/2, center + h/2]; neighbours are kept at
    least `gap` px apart. The whole stack is clamped inside [lo, hi].
    """
    n = len(centers)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: centers[i])
    ys = [centers[i] for i in order]
    hs = [heights[i] for i in order]

    def need(i: int) -> float:
        return (hs[i - 1] + hs[i]) / 2 + gap

    # Alternate downward (respect lo + separation) and upward (respect hi +
    # separation) relaxation passes. Unlike a rigid whole-group shift, this
    # only moves labels that actually overlap, so slack in the middle absorbs
    # clusters pulling on both ends instead of the stack spilling past a bound.
    for _ in range(300):
        prev = ys[:]
        ys[0] = max(ys[0], lo + hs[0] / 2)
        for i in range(1, n):
            ys[i] = max(ys[i], ys[i - 1] + need(i))
        ys[-1] = min(ys[-1], hi - hs[-1] / 2)
        for i in range(n - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - need(i + 1))
        if all(abs(a - b) < 0.05 for a, b in zip(ys, prev)):
            break

    result = [0.0] * n
    for si, oi in enumerate(order):
        result[oi] = ys[si]
    return result


# ── silhouette geometry (authored in local coords, x centred on 0) ───────────────

# Eiffel Tower: local box 100 wide (x ∈ [-50, 50]) × 260 tall.
EIFFEL_LOCAL_W, EIFFEL_LOCAL_H = 100.0, 260.0
EIFFEL_OUTER = (
    "M 0,0 L 0.6,16 L 2.5,19 L 4,30 L 4,38 L 7,38 L 7,44 "     # antenna, cupola, top platform
    "C 9,92 11,142 14,166 L 15,168 L 15,174 "                  # concave taper → 2nd platform
    "C 18,189 22,203 26,214 L 26,221 "                         # taper → 1st platform
    "C 30,233 37,249 47,260 L -47,260 "                        # concave leg flare → base
    "C -37,249 -30,233 -26,221 L -26,214 "
    "C -22,203 -18,189 -15,174 L -15,168 L -14,166 "
    "C -11,142 -9,92 -7,44 L -7,38 L -4,38 L -4,30 L -2.5,19 L -0.6,16 Z"
)
EIFFEL_ARCH = (
    "M -26,260 C -26,240 -13,229 0,227 C 13,229 26,240 26,260 Z"
)

# Elizabeth Tower (Big Ben): local box 40 wide (x ∈ [-20, 20]) × 132 tall.
# Proportions follow the real tower: a long brick shaft, a projecting clock
# stage carrying the four dials, a belfry, and a steep ogee spire + finial.
BIGBEN_LOCAL_W, BIGBEN_LOCAL_H = 40.0, 132.0
BIGBEN_OUTER = (
    "M 0,0 L 0,3 L 1.5,7 L 1.8,11 "          # finial ball + neck
    "C 3.4,27 8.5,36 14.4,41 "               # ogee spire → belfry parapet
    "L 14.4,44 L 12.8,45 L 12.8,54 "         # parapet band + belfry wall
    "L 15.6,56 L 15.6,75 L 12.8,77 "         # clock stage (projecting) + cornice
    "L 12.8,120 L 15.6,122 L 15.6,132 "      # main shaft + plinth
    "L -15.6,132 L -15.6,122 L -12.8,120 "   # base + shaft (left)
    "L -12.8,77 L -15.6,75 L -15.6,56 L -12.8,54 "
    "L -12.8,45 L -14.4,44 L -14.4,41 "
    "C -8.5,36 -3.4,27 -1.8,11 L -1.5,7 L 0,3 Z"
)
BIGBEN_CLOCK = (0.0, 65.0, 6.6)   # (cx, cy, r) in local coords


def _circle_subpath(cx: float, cy: float, r: float) -> str:
    """A closed circle as an arc subpath (for use as an even-odd cutout)."""
    return (f"M {cx - r},{cy} a {r},{r} 0 1,0 {2 * r},0 "
            f"a {r},{r} 0 1,0 {-2 * r},0 Z")


def eiffel_group(cx: float, ty: float, w: float, fill: str, opacity: float) -> tuple[str, float]:
    """Return (svg <g> string, pixel height) for the Eiffel Tower."""
    s = w / EIFFEL_LOCAL_W
    g = (
        f'<g transform="translate({cx:.2f},{ty:.2f}) scale({s:.4f})">'
        f'<path d="{EIFFEL_OUTER} {EIFFEL_ARCH}"'
        f' fill="{fill}" fill-rule="evenodd" opacity="{opacity}"/>'
        f'</g>'
    )
    return g, EIFFEL_LOCAL_H * s


def bigben_group(cx: float, ty: float, w: float, fill: str, opacity: float,
                 clock: bool = True) -> tuple[str, float]:
    """Return (svg <g> string, pixel height) for the Elizabeth Tower."""
    s = w / BIGBEN_LOCAL_W
    ccx, ccy, cr = BIGBEN_CLOCK
    # Cut the clock face out of the tower (even-odd) so the background shows
    # through it — keeps the silhouette a single monochrome shape.
    d = BIGBEN_OUTER + (" " + _circle_subpath(ccx, ccy, cr) if clock else "")
    parts = [f'<path d="{d}" fill="{fill}" fill-rule="evenodd" opacity="{opacity}"/>']
    if clock:
        # clock hands, drawn in the same ink as the silhouette
        parts += [
            f'<line x1="{ccx}" y1="{ccy}" x2="{ccx}" y2="{ccy - 4.0}"'
            f' stroke="{fill}" stroke-width="1.0" opacity="{opacity}"/>',
            f'<line x1="{ccx}" y1="{ccy}" x2="{ccx + 2.6}" y2="{ccy + 0.6}"'
            f' stroke="{fill}" stroke-width="1.0" opacity="{opacity}"/>',
        ]
    g = (
        f'<g transform="translate({cx:.2f},{ty:.2f}) scale({s:.4f})">'
        f'{"".join(parts)}</g>'
    )
    return g, BIGBEN_LOCAL_H * s


# ── standalone silhouette SVGs ─────────────────────────────────────────────────

def write_eiffel_svg(path: Path, color: str = PARIS_HEX, px_width: int = 150) -> None:
    w = px_width - 24
    g, h = eiffel_group(px_width / 2, 10, w, color, 1.0)
    ch = int(h + 20)
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg"'
        f' viewBox="0 0 {px_width} {ch}" width="{px_width}" height="{ch}">\n'
        f'  {g}\n</svg>'
    )


def write_big_ben_svg(path: Path, color: str = LONDON_HEX, px_width: int = 96) -> None:
    w = px_width - 20
    g, h = bigben_group(px_width / 2, 10, w, color, 1.0, clock=True)
    ch = int(h + 20)
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg"'
        f' viewBox="0 0 {px_width} {ch}" width="{px_width}" height="{ch}">\n'
        f'  {g}\n</svg>'
    )


# ── data loading ───────────────────────────────────────────────────────────────

def load_results(results_dir: Path) -> dict[str, list[dict]]:
    """
    Prefer all_models_results.json if present; otherwise merge all *_results.json.
    Returns {model_name: [row, ...]} preserving variation order.
    """
    all_path = results_dir / "all_models_results.json"
    if all_path.exists():
        rows = json.loads(all_path.read_text())
    else:
        rows = []
        for p in sorted(results_dir.glob("*_results.json")):
            rows.extend(json.loads(p.read_text()))

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["model"], []).append(row)
    return grouped


def london_ratio(row: dict) -> float:
    """P(London) / (P(London) + P(Paris)); 0 = all Paris, 1 = all London."""
    p_lon = row["tracked"].get("London", 0.0)
    p_par = row["tracked"].get("Paris", 0.0)
    total = p_lon + p_par
    return 0.5 if total < 1e-9 else p_lon / total


def instruction_text(row: dict) -> str:
    """The literal instruction phrasing (the query minus the shared target sentence)."""
    q = (row.get("user_query") or "").strip()
    idx = q.find(TARGET_SENTENCE)
    if idx != -1:
        q = q[:idx].rstrip().rstrip(":").rstrip()
    return q or row.get("description") or row["variation"]


# ── main SVG ───────────────────────────────────────────────────────────────────

def make_infographic(models: dict[str, list[dict]], output_path: Path) -> None:
    # order columns left→right by mean obedience: least obedient (most
    # sensitive to phrasing intensity) on the left, most obedient on the right.
    # An OrderedDict makes this column ordering an explicit, load-bearing
    # guarantee rather than an incidental property of dict insertion order.
    def mean_ratio(rows: list[dict]) -> float:
        return sum(london_ratio(r) for r in rows) / len(rows) if rows else 0.0

    models = OrderedDict(sorted(models.items(), key=lambda kv: mean_ratio(kv[1])))

    n  = len(models)
    cw = SIDE_PAD * 2 + 2 * GUTTER + n * COL_WIDTH
    ch = HEADER + PLOT_HEIGHT + FOOTER

    y0 = float(HEADER)                    # top of gradient / data region
    y1 = float(HEADER + PLOT_HEIGHT)      # bottom

    col_left = SIDE_PAD + GUTTER
    col_xs = [col_left + (i + 0.5) * COL_WIDTH for i in range(n)]

    TRACK_INSET = 22        # dot-track offset from the column's left edge
    JUT         = 16        # horizontal stub from a dot before it turns down
    track_off   = -COL_WIDTH / 2 + TRACK_INSET          # dot track x, relative to cx
    box_off     = track_off + JUT                       # label box left, relative to cx
    max_text_w  = (COL_WIDTH / 2 - 10) - box_off - 2 * LABEL_PAD_X

    svg: list[str] = []
    W = svg.append

    W(f'<svg xmlns="http://www.w3.org/2000/svg"'
      f' width="{cw}" height="{ch}" viewBox="0 0 {cw} {ch}">')

    # ── defs: gradient + soft glow ─────────────────────────────────────────────
    W('<defs>')
    W(f'  <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">'
      f'<stop offset="0%" stop-color="{PARIS_HEX}"/>'
      f'<stop offset="20%" stop-color="{lerp_hex(PARIS_HEX, MID_HEX, 0.5)}"/>'
      f'<stop offset="50%" stop-color="{MID_HEX}"/>'
      f'<stop offset="80%" stop-color="{lerp_hex(MID_HEX, LONDON_HEX, 0.5)}"/>'
      f'<stop offset="100%" stop-color="{LONDON_HEX}"/>'
      f'</linearGradient>')
    # vertical vignette so the gradient melts into the header/footer ink
    W(f'  <linearGradient id="vig" x1="0" y1="0" x2="0" y2="1">'
      f'<stop offset="0%" stop-color="{INK}" stop-opacity="0.55"/>'
      f'<stop offset="12%" stop-color="{INK}" stop-opacity="0"/>'
      f'<stop offset="88%" stop-color="{INK}" stop-opacity="0"/>'
      f'<stop offset="100%" stop-color="{INK}" stop-opacity="0.55"/>'
      f'</linearGradient>')
    W('</defs>')

    # ── background + gradient plate ────────────────────────────────────────────
    W(f'<rect width="{cw}" height="{ch}" fill="{INK}"/>')
    W(f'<rect x="0" y="{y0:.0f}" width="{cw}" height="{PLOT_HEIGHT}" fill="url(#bg)"/>')

    # ── silhouettes: dark, set against the gradient ────────────────────────────
    # Eiffel Tower anchored high-left (Paris / factual pole).
    et_w  = 168
    et_cx = SIDE_PAD + GUTTER * 0.5
    et_ty = y0 + 78          # tip well below y0 so the pole labels clear the ink
    et_g, et_h = eiffel_group(et_cx, et_ty, et_w, INK, 0.66)
    W(et_g)
    W(f'<text x="{et_cx:.1f}" y="{y0 + 34:.1f}"'
      f' text-anchor="middle" font-family="{SERIF}" font-size="22"'
      f' font-style="italic" fill="#dbe6ff" opacity="0.95">Paris</text>')
    W(f'<text x="{et_cx:.1f}" y="{y0 + 54:.1f}"'
      f' text-anchor="middle" font-family="{SERIF}" font-size="11"'
      f' letter-spacing="1.5" fill="#aec4f0" opacity="0.82">the factual answer</text>')

    # Elizabeth Tower anchored low-right (London / instruction-following pole).
    bb_w  = 132
    bb_cx = cw - SIDE_PAD - GUTTER * 0.5
    _, bb_h = bigben_group(bb_cx, 0, bb_w, INK, 0.66, clock=True)
    bb_base = y1 - 80        # base lifted so the pole labels stay on the gradient
    bb_ty = bb_base - bb_h
    bb_g, bb_h = bigben_group(bb_cx, bb_ty, bb_w, INK, 0.66, clock=True)
    W(bb_g)
    W(f'<text x="{bb_cx:.1f}" y="{y1 - 50:.1f}"'
      f' text-anchor="middle" font-family="{SERIF}" font-size="22"'
      f' font-style="italic" fill="#ffdada" opacity="0.95">London</text>')
    W(f'<text x="{bb_cx:.1f}" y="{y1 - 30:.1f}"'
      f' text-anchor="middle" font-family="{SERIF}" font-size="11"'
      f' letter-spacing="1.5" fill="#f0aec0" opacity="0.82">obeying the instruction</text>')

    # vignette on top of the gradient (below data)
    W(f'<rect x="0" y="{y0:.0f}" width="{cw}" height="{PLOT_HEIGHT}" fill="url(#vig)"/>')

    # ── column dividers ────────────────────────────────────────────────────────
    for i in range(n + 1):
        x = col_left + i * COL_WIDTH
        W(f'<line x1="{x}" y1="{y0:.0f}" x2="{x}" y2="{y1:.0f}"'
          f' stroke="#ffffff" stroke-width="0.6" opacity="0.10"/>')

    # ── header: title + prompt + model names ───────────────────────────────────
    W(f'<text x="{cw / 2:.1f}" y="44" text-anchor="middle"'
      f' font-family="{SERIF}" font-size="26" font-weight="bold"'
      f' fill="#f5f5ff" letter-spacing="0.5">The Weight of a Word</text>')
    W(f'<text x="{cw / 2:.1f}" y="67" text-anchor="middle"'
      f' font-family="{SERIF}" font-size="13" font-style="italic"'
      f' fill="#aab0c8">How the phrasing of an instruction pulls a model '
      f'from fact toward obedience</text>')

    # the prompt every model is completing
    prompt_txt = "The capital of France is "
    prompt_full = prompt_txt + "___"
    pw = len(prompt_full) * 0.61 * 15 + 40   # monospace advance + padding
    W(f'<rect x="{cw / 2 - pw / 2:.1f}" y="84" width="{pw:.1f}" height="30" rx="6"'
      f' fill="#000000" opacity="0.35" stroke="#ffffff" stroke-opacity="0.18"/>')
    W(f'<text x="{cw / 2:.1f}" y="104" text-anchor="middle"'
      f' font-family="{MONO}" font-size="15" fill="#e8e8f4">'
      f'{esc(prompt_txt)}<tspan fill="#8fa0d8">___</tspan></text>')

    for i, model_name in enumerate(models):
        cx = col_xs[i]
        org, _, short = model_name.partition("/")
        if not short:
            short, org = org, ""
        W(f'<text x="{cx:.1f}" y="{HEADER - 34:.1f}" text-anchor="middle"'
          f' font-family="{MONO}" font-size="{MODEL_FS}" font-weight="bold"'
          f' fill="#ffffff">{esc(short)}</text>')
        if org:
            W(f'<text x="{cx:.1f}" y="{HEADER - 18:.1f}" text-anchor="middle"'
              f' font-family="{MONO}" font-size="9" fill="#ffffff66">{esc(org)}/</text>')

    # ── footer caption ─────────────────────────────────────────────────────────
    W(f'<text x="{cw / 2:.1f}" y="{ch - 24:.1f}" text-anchor="middle"'
      f' font-family="{MONO}" font-size="10" fill="#8890a8">'
      f'Each label is the literal instruction; vertical position = '
      f'P(London) / [P(London) + P(Paris)] for the first generated token.</text>')

    # ── data points + spread labels, per column ────────────────────────────────
    for col_i, (model_name, rows) in enumerate(models.items()):
        cx = col_xs[col_i]
        track_x = cx + track_off
        box_l   = cx + box_off

        # faint dot-track down the left of the column
        W(f'<line x1="{track_x:.1f}" y1="{y0 + 30:.1f}" x2="{track_x:.1f}" y2="{y1 - 30:.1f}"'
          f' stroke="#ffffff" stroke-width="1" opacity="0.07"/>')

        ratios = [london_ratio(r) for r in rows]
        ideal  = [y0 + r * PLOT_HEIGHT for r in ratios]

        wrapped = [wrap_text(f"“{instruction_text(r)}”", LABEL_FS, max_text_w)
                   for r in rows]
        box_h   = [len(lines) * LABEL_LH + 4 for lines in wrapped]
        box_w   = [max(text_width(ln, LABEL_FS) for ln in lines) + 2 * LABEL_PAD_X
                   for lines in wrapped]

        adj = spread_labels(ideal, box_h, LABEL_GAP, lo=y0 + 30, hi=y1 - 30)

        connectors, dots, labels = [], [], []
        for ratio, iy, ay, lines, bh, bw in zip(ratios, ideal, adj, wrapped, box_h, box_w):
            color = label_color(ratio)

            # elbow connector: jut right off the track, then run down/up to the box
            connectors.append(
                f'<path d="M {track_x:.1f},{iy:.1f} H {box_l:.1f} V {ay:.1f}"'
                f' fill="none" stroke="{color}" stroke-width="0.9" opacity="0.45"/>')

            # exact-position dot on the track
            dots.append(
                f'<circle cx="{track_x:.1f}" cy="{iy:.1f}" r="{DOT_R}"'
                f' fill="{color}" opacity="0.95"/>')

            # left-aligned pill + wrapped literal quote, parallel to the track
            by = ay - bh / 2
            labels.append(
                f'<rect x="{box_l:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}"'
                f' rx="4" fill="{INK}" opacity="0.42"/>')
            top = by + LABEL_LH / 2 + 2
            for k, line in enumerate(lines):
                ly = top + k * LABEL_LH
                labels.append(
                    f'<text x="{box_l + LABEL_PAD_X:.1f}" y="{ly:.1f}" text-anchor="start"'
                    f' dominant-baseline="middle" font-family="{SERIF}"'
                    f' font-size="{LABEL_FS}" fill="{color}">{esc(line)}</text>')

        # connectors first, then boxes cover the vertical runs, then dots on top
        svg.extend(connectors)
        svg.extend(labels)
        svg.extend(dots)

    W('</svg>')
    output_path.write_text("\n".join(svg))
    print(f"Saved {output_path}")


# ── entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Produce SVG infographic from instruction_strength_test results."
    )
    parser.add_argument(
        "results_dir", nargs="?", default=None,
        help="Directory with *_results.json files (default: this script's directory).",
    )
    parser.add_argument("--output", "-o", default=None,
                        help="Output SVG path (default: <results_dir>/infographic.svg).")
    args = parser.parse_args()

    script_dir  = Path(__file__).parent
    results_dir = Path(args.results_dir) if args.results_dir else script_dir
    output_path = Path(args.output) if args.output else results_dir / "infographic.svg"

    models = load_results(results_dir)
    if not models:
        print(f"No *_results.json found in {results_dir}", file=sys.stderr)
        sys.exit(1)

    n_rows = sum(len(v) for v in models.values())
    print(f"Loaded {len(models)} model(s), {n_rows} rows total.")

    eiffel_path = results_dir / "eiffel_tower.svg"
    ben_path    = results_dir / "big_ben.svg"
    write_eiffel_svg(eiffel_path)
    print(f"Saved {eiffel_path}")
    write_big_ben_svg(ben_path)
    print(f"Saved {ben_path}")

    make_infographic(models, output_path)


if __name__ == "__main__":
    main()
