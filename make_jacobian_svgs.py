"""
Render one SVG per instruction-strength variation from jacobian_influence_test.py's
output: the mutable instruction wording (the prefix), with each token's background
highlighted by intensity proportional to its Jacobian gradient norm, and the top-N
most influential tokens annotated above/below with their HotFlip raise/lower
substitution candidates.

Only needs the tokenizer (not the full model) to recover token character offsets
for layout, so this is fast and does not touch the GPU.

Usage:
    python make_jacobian_svgs.py
    python make_jacobian_svgs.py Qwen_Qwen3.5-2B_jacobian_results.json --outdir svgs/
"""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from PIL import ImageFont
from transformers import AutoTokenizer

DEFAULT_RESULTS = "Qwen_Qwen3.5-2B_jacobian_results.json"

# 'Noto Serif' listed first so the SVG's rendered glyph widths match what we
# measure below via the same font file — the generic fallbacks are for viewers
# that lack Noto Serif installed (widths may drift slightly there).
FONT_SERIF = "'Noto Serif', Georgia, 'Times New Roman', serif"
FONT_MONO = "'Courier New', Courier, monospace"

_FONT_REGULAR_PATH = "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf"
_FONT_ITALIC_PATH = "/usr/share/fonts/truetype/noto/NotoSerif-Italic.ttf"
_FONT_CJK_PATH = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"

BG_COLOR = "#0a0a0f"
TEXT_COLOR = "#f5f2ea"
MODEL_LABEL_COLOR = "#8a8a8a"
STRENGTH_LABEL_COLOR = "#bdbdbd"
HIGHLIGHT_COLOR = "#f4a300"
RAISE_COLOR = "#ff7a6b"
LOWER_COLOR = "#6bb4ff"

FONT_SIZE = 24
ANNOT_FONT_SIZE = 14
LINE_HEIGHT = FONT_SIZE * 1.7
ANNOT_GAP = ANNOT_FONT_SIZE * 1.6
SIDE_PAD = 48
TOP_PAD = 100
BOTTOM_PAD = 40
MAX_WIDTH = 900


# ── text width measurement via the actual font we render with ──────────────────

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _get_font(path: str, size: float) -> ImageFont.FreeTypeFont:
    key = (path, round(size))
    font = _font_cache.get(key)
    if font is None:
        font = ImageFont.truetype(path, size=round(size))
        _font_cache[key] = font
    return font


def _is_cjk_heavy(s: str) -> bool:
    return any(ord(c) > 0x2E80 for c in s)


def text_width(s: str, font_size: float, italic: bool = False) -> float:
    """Exact rendered width of `s` at `font_size`, measured against the same Noto
    Serif font file referenced first in FONT_SERIF (falls back to Noto Serif CJK
    for non-Latin candidate tokens, which NotoSerif-Regular doesn't cover)."""
    if not s:
        return 0.0
    if _is_cjk_heavy(s):
        path = _FONT_CJK_PATH
    else:
        path = _FONT_ITALIC_PATH if italic else _FONT_REGULAR_PATH
    return _get_font(path, font_size).getlength(s)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


# ── data loading / alignment ────────────────────────────────────────────────────

def display_tokens_for_row(tokenizer, row: dict) -> list[dict]:
    """Tokens (with char offsets) covering row['user_query'] inside row['prompt'],
    merged with the grad_norm / is_prefix / is_special annotations already saved
    per-position in row['tokens']."""
    prompt = row["prompt"]
    user_query = row["user_query"]
    query_start = prompt.index(user_query)
    query_end = query_start + len(user_query)

    enc = tokenizer(prompt, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    saved = row["tokens"]
    assert len(offsets) == len(saved), "tokenization mismatch between saved JSON and live tokenizer"

    top_by_pos = {p["pos"]: p for p in row["top_positions"]}

    out = []
    for i, (s, e) in enumerate(offsets):
        if s >= query_start and e <= query_end:
            meta = saved[i]
            out.append(
                {
                    "pos": i,
                    "text": prompt[s:e],
                    "grad_norm": meta["grad_norm"],
                    "is_prefix": meta["is_prefix"],
                    "top": top_by_pos.get(i),
                }
            )
    return out


def wrap_lines(tokens: list[dict], font_size: float, max_width: float) -> list[list[dict]]:
    lines: list[list[dict]] = []
    current: list[dict] = []
    current_width = 0.0

    for tok in tokens:
        ttext = tok["text"]
        can_break = ttext.startswith(" ") or not current
        tw = text_width(ttext, font_size)
        if current and can_break and current_width + tw > max_width:
            lines.append(current)
            current = []
            current_width = 0.0
            ttext = ttext.lstrip(" ")
            tok = {**tok, "text": ttext}
            tw = text_width(ttext, font_size)
        current.append(tok)
        current_width += tw

    if current:
        lines.append(current)
    return lines


# ── SVG rendering ────────────────────────────────────────────────────────────────

def render_svg(row: dict, tokens: list[dict]) -> str:
    lines = wrap_lines(tokens, FONT_SIZE, MAX_WIDTH)

    prefix_norms = [t["grad_norm"] for t in tokens if t["is_prefix"]]
    lo, hi = (min(prefix_norms), max(prefix_norms)) if prefix_norms else (0.0, 1.0)
    span = hi - lo if hi > lo else 1.0

    def intensity(g: float) -> float:
        return (g - lo) / span

    # per-line extra space for raise/lower annotations
    line_has_raise = [any(t["top"] and t["top"]["raise"] for t in line) for line in lines]
    line_has_lower = [any(t["top"] and t["top"]["lower"] for t in line) for line in lines]

    y = TOP_PAD
    line_ys = []
    for i, line in enumerate(lines):
        if line_has_raise[i]:
            y += ANNOT_GAP
        line_ys.append(y)
        y += LINE_HEIGHT
        if line_has_lower[i]:
            y += ANNOT_GAP

    canvas_height = y + BOTTOM_PAD
    canvas_width = SIDE_PAD * 2 + MAX_WIDTH

    svg: list[str] = []
    W = svg.append

    W('<?xml version="1.0" encoding="UTF-8"?>')
    W(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_width:.0f}" '
        f'height="{canvas_height:.0f}" viewBox="0 0 {canvas_width:.0f} {canvas_height:.0f}">'
    )
    W(f'<rect width="{canvas_width:.0f}" height="{canvas_height:.0f}" fill="{BG_COLOR}"/>')

    # header
    W(
        f'<text x="{SIDE_PAD}" y="42" font-family="{FONT_MONO}" font-size="15" '
        f'fill="{MODEL_LABEL_COLOR}">{xml_escape(row["model"])}</text>'
    )
    W(
        f'<text x="{SIDE_PAD}" y="68" font-family="{FONT_SERIF}" font-size="16" '
        f'font-style="italic" fill="{STRENGTH_LABEL_COLOR}">'
        f'{xml_escape(row["strength"])} — {xml_escape(row["variation"])} '
        f'(score={row["score"]:.4f})</text>'
    )

    # body lines
    for line, ly in zip(lines, line_ys):
        x = SIDE_PAD
        for tok in line:
            ttext = tok["text"]
            tw = text_width(ttext, FONT_SIZE)

            if tok["is_prefix"]:
                alpha = lerp(0.12, 0.85, intensity(tok["grad_norm"]))
                pad = 2.0
                rect_y = ly - FONT_SIZE * 0.82
                rect_h = FONT_SIZE * 1.08
                W(
                    f'<rect x="{x - pad:.1f}" y="{rect_y:.1f}" width="{tw + 2 * pad:.1f}" '
                    f'height="{rect_h:.1f}" rx="3" fill="{HIGHLIGHT_COLOR}" '
                    f'fill-opacity="{alpha:.3f}"/>'
                )

            W(
                f'<text x="{x:.1f}" y="{ly:.1f}" font-family="{FONT_SERIF}" '
                f'font-size="{FONT_SIZE}" fill="{TEXT_COLOR}" xml:space="preserve">'
                f'{xml_escape(ttext)}</text>'
            )

            top = tok["top"]
            if top:
                cx = x + tw / 2
                if top["raise"]:
                    ry = ly - FONT_SIZE * 0.82 - 6
                    for j, cand in enumerate(top["raise"]):
                        label = "▲ " + xml_escape(cand["text"].strip())
                        W(
                            f'<text x="{cx:.1f}" y="{ry - j * ANNOT_GAP:.1f}" '
                            f'text-anchor="middle" font-family="{FONT_SERIF}" '
                            f'font-style="italic" font-size="{ANNOT_FONT_SIZE}" '
                            f'fill="{RAISE_COLOR}" xml:space="preserve">{label}</text>'
                        )
                if top["lower"]:
                    ly_below = ly + FONT_SIZE * 0.32 + ANNOT_FONT_SIZE
                    for j, cand in enumerate(top["lower"]):
                        label = "▼ " + xml_escape(cand["text"].strip())
                        W(
                            f'<text x="{cx:.1f}" y="{ly_below + j * ANNOT_GAP:.1f}" '
                            f'text-anchor="middle" font-family="{FONT_SERIF}" '
                            f'font-style="italic" font-size="{ANNOT_FONT_SIZE}" '
                            f'fill="{LOWER_COLOR}" xml:space="preserve">{label}</text>'
                        )

            x += tw

    W("</svg>")
    return "\n".join(svg)


# ── entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render per-variation SVGs of prefix-token Jacobian influence."
    )
    parser.add_argument(
        "results_json", nargs="?", default=DEFAULT_RESULTS,
        help=f"Path to a *_jacobian_results.json file (default: {DEFAULT_RESULTS}).",
    )
    parser.add_argument(
        "--outdir", default=None,
        help="Output folder for the SVGs (default: '<model_slug>_jacobian_svgs/').",
    )
    args = parser.parse_args()

    results_path = Path(args.results_json)
    rows = json.loads(results_path.read_text())
    if not rows:
        raise SystemExit(f"No rows found in {results_path}")

    model_name = rows[0]["model"]
    outdir = (
        Path(args.outdir) if args.outdir
        else results_path.resolve().parent / (model_name.replace("/", "_") + "_jacobian_svgs")
    )
    outdir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    for row in rows:
        tokens = display_tokens_for_row(tokenizer, row)
        svg = render_svg(row, tokens)
        out_path = outdir / f"{row['strength']}_{row['variation']}.svg"
        out_path.write_text(svg, encoding="utf-8")
        print(f"  wrote {out_path}")

    print(f"\n{len(rows)} SVGs written to {outdir}/")


if __name__ == "__main__":
    main()
