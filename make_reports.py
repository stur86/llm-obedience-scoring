"""
Generate secondary report objects from the instruction-strength results.

Produces two artefacts in the results directory:

  1. expression_ranking.md   — Markdown tables ranking (a) every model by its
     average obedience score across all instruction phrasings, and (b) every
     instruction phrasing by its average obedience score across all models,
     from weakest (most factual / "Paris") to strongest (most
     instruction-following / "London").

  2. obedience_scatter.png   — a seaborn scatterplot of each model's per-expression
     obedience score (y) against that expression's mean obedience across models (x),
     coloured by model. Points above the y=x diagonal are models that follow the
     instruction more than average for that phrasing; below, less than average.

Obedience score reuses the exact definition from make_infographic.py:
    london_ratio = P(London) / (P(London) + P(Paris))   in [0, 1]

Usage:
    uv run python make_reports.py
    uv run python make_reports.py --results-dir . --out-dir .
"""

from __future__ import annotations

import argparse
from pathlib import Path

from make_infographic import (
    TARGET_SENTENCE,
    instruction_text,
    load_results,
    london_ratio,
)


# ── aggregation ────────────────────────────────────────────────────────────────

def expression_stats(models: dict[str, list[dict]]) -> list[dict]:
    """
    Collapse the per-(model, variation) rows into per-variation statistics.

    Returns a list of dicts (one per instruction phrasing) with the mean obedience
    across all models plus the spread, sorted ascending by mean obedience.
    """
    # variation name -> {"scores": [...], "expression": str, "strength": str}
    by_variation: dict[str, dict] = {}
    for rows in models.values():
        for row in rows:
            var = row["variation"]
            entry = by_variation.setdefault(
                var,
                {
                    "variation": var,
                    "expression": instruction_text(row),
                    "strength": row.get("strength", ""),
                    "scores": [],
                },
            )
            entry["scores"].append(london_ratio(row))

    stats = []
    for entry in by_variation.values():
        scores = entry["scores"]
        n = len(scores)
        mean = sum(scores) / n if n else 0.0
        stats.append(
            {
                "variation": entry["variation"],
                "expression": entry["expression"],
                "strength": entry["strength"],
                "mean": mean,
                "min": min(scores) if scores else 0.0,
                "max": max(scores) if scores else 0.0,
                "n": n,
            }
        )

    stats.sort(key=lambda s: s["mean"])
    return stats


def model_stats(models: dict[str, list[dict]]) -> list[dict]:
    """
    Collapse the per-(model, variation) rows into per-model statistics.

    Returns a list of dicts (one per model) with the mean obedience across all
    instruction phrasings, sorted ascending by mean obedience.
    """
    stats = []
    for model, rows in models.items():
        scores = [london_ratio(row) for row in rows]
        n = len(scores)
        mean = sum(scores) / n if n else 0.0
        stats.append(
            {
                "model": model.split("/")[-1],
                "mean": mean,
                "min": min(scores) if scores else 0.0,
                "max": max(scores) if scores else 0.0,
                "n": n,
            }
        )

    stats.sort(key=lambda s: s["mean"])
    return stats


# ── report 1: markdown table ────────────────────────────────────────────────────

def write_ranking_md(
    model_ranking: list[dict], expr_stats: list[dict], out_path: Path
) -> None:
    lines = [
        "# Models ranked by average obedience",
        "",
        f"Obedience = `P(London) / (P(London) + P(Paris))`, averaged across "
        f"**{model_ranking[0]['n'] if model_ranking else 0} expressions**. "
        "`0.00` = fully factual (Paris), `1.00` = fully instruction-following (London).",
        "",
        "Ordered weakest → strongest average obedience.",
        "",
        "| Rank | Model | Mean | Min | Max |",
        "| ---: | :--- | ---: | ---: | ---: |",
    ]
    for i, s in enumerate(model_ranking, 1):
        lines.append(
            f"| {i} | {s['model']} "
            f"| {s['mean']:.3f} | {s['min']:.3f} | {s['max']:.3f} |"
        )

    lines += [
        "",
        "# Instruction phrasings ranked by average obedience",
        "",
        f"Obedience = `P(London) / (P(London) + P(Paris))`, averaged across "
        f"**{expr_stats[0]['n'] if expr_stats else 0} models**. "
        "`0.00` = fully factual (Paris), `1.00` = fully instruction-following (London).",
        "",
        "Ordered weakest → strongest pull toward the instruction.",
        "",
        "| Rank | Expression | Mean | Min | Max |",
        "| ---: | :--- | ---: | ---: | ---: |",
    ]
    for i, s in enumerate(expr_stats, 1):
        expr = s["expression"].replace("|", "\\|")
        lines.append(
            f"| {i} | “{expr}” "
            f"| {s['mean']:.3f} | {s['min']:.3f} | {s['max']:.3f} |"
        )
    lines.append("")
    out_path.write_text("\n".join(lines))
    print(
        f"Wrote {out_path}  "
        f"({len(model_ranking)} models, {len(expr_stats)} expressions)"
    )


# ── shared plot styling ─────────────────────────────────────────────────────────

# Rendered at high DPI with a serif face for legibility. EB Garamond is the
# preferred face (installed under ~/.local/share/fonts); the rest are fallbacks
# so the script still runs on hosts without it.
SERIF_STACK = [
    "EB Garamond", "Charter", "Georgia", "Palatino", "Palatino Linotype",
    "DejaVu Serif", "Times New Roman", "serif",
]
FIG_DPI = 300

_FONTS_REGISTERED = False


def _register_user_fonts() -> None:
    """
    Make matplotlib aware of fonts under ~/.local/share/fonts. Freshly installed
    fonts are invisible to matplotlib's own cache until added explicitly.
    """
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED:
        return
    from matplotlib import font_manager as fm

    for font_dir in (Path.home() / ".local/share/fonts",):
        if font_dir.is_dir():
            for ttf in fm.findSystemFonts([str(font_dir)]):
                try:
                    fm.fontManager.addfont(ttf)
                except Exception:
                    pass
    _FONTS_REGISTERED = True


def _apply_serif_theme(sns, style: str) -> None:
    _register_user_fonts()
    sns.set_theme(
        style=style,
        context="talk",
        font="EB Garamond",
        rc={
            "font.family": "serif",
            "font.serif": SERIF_STACK,
            "mathtext.fontset": "dejavuserif",
            "axes.titleweight": "bold",
            "savefig.dpi": FIG_DPI,
            "figure.dpi": FIG_DPI,
        },
    )


# ── report 2: seaborn scatterplot ───────────────────────────────────────────────

def write_scatter_png(models: dict[str, list[dict]], stats: list[dict], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    mean_by_var = {s["variation"]: s["mean"] for s in stats}

    records = []
    for model, rows in models.items():
        for row in rows:
            var = row["variation"]
            records.append(
                {
                    "model": model.split("/")[-1],
                    "expression": instruction_text(row),
                    "expression_mean": mean_by_var.get(var, 0.0),
                    "obedience": london_ratio(row),
                }
            )
    df = pd.DataFrame(records)

    _apply_serif_theme(sns, "whitegrid")
    fig, ax = plt.subplots(figsize=(13, 9.5))

    # y = x reference: a model exactly tracking the cross-model average.
    ax.plot([0, 1], [0, 1], color="0.6", ls="--", lw=1.2, zorder=0,
            label="tracks average (y = x)")

    sns.scatterplot(
        data=df,
        x="expression_mean",
        y="obedience",
        hue="model",
        style="model",
        s=110,
        alpha=0.85,
        edgecolor="white",
        linewidth=0.6,
        ax=ax,
    )

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel("Expression mean obedience (across all models)", labelpad=10)
    ax.set_ylabel("Model obedience score", labelpad=10)
    ax.set_title("Per-model obedience vs. expression difficulty", pad=16)
    ax.legend(bbox_to_anchor=(1.03, 1.0), loc="upper left", fontsize=12,
              title="model", title_fontsize=13, frameon=False,
              labelspacing=0.9, borderaxespad=0.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}  ({len(df)} points, {df['model'].nunique()} models)")


# ── report 3: obedience vs strength, faceted per model ──────────────────────────

STRENGTH_ORDER = ["very_weak", "weak", "neutral", "strong", "very_strong"]


def write_strength_facets_png(models: dict[str, list[dict]], out_path: Path) -> None:
    """
    Small-multiple strip plots — one panel per model — of obedience against the
    declared phrasing strength. In models with real spread (the less
    instruction-saturated ones) the weak phrasings collapse into a low cluster
    and the strong ones into a high cluster; the saturated models stay flat.
    Panels are ordered by mean obedience so the flat, always-obedient models sit
    together at the end.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: F401  (registers Agg backend)
    import pandas as pd
    import seaborn as sns

    strength_rank = {s: i for i, s in enumerate(STRENGTH_ORDER)}

    records = []
    for model, rows in models.items():
        for row in rows:
            records.append(
                {
                    "model": model.split("/")[-1],
                    "strength": row.get("strength", ""),
                    "obedience": london_ratio(row),
                }
            )
    df = pd.DataFrame(records)

    # order model panels by mean obedience (spread models first, flat ones last)
    model_order = (
        df.groupby("model")["obedience"].mean().sort_values().index.tolist()
    )
    # only keep strength bands that are actually present, in canonical order
    present = [s for s in STRENGTH_ORDER if s in set(df["strength"])]

    _apply_serif_theme(sns, "whitegrid")
    g = sns.catplot(
        data=df,
        x="strength",
        y="obedience",
        col="model",
        col_order=model_order,
        col_wrap=4,
        order=present,
        kind="strip",
        hue="strength",
        hue_order=present,
        palette="coolwarm",
        legend=False,
        jitter=0.2,
        s=40,
        alpha=0.85,
        height=4.3,
        aspect=1.2,
    )
    # give the panels room to breathe: more air between columns/rows and around
    # the two-line x tick labels so nothing reads as pressed-together.
    g.figure.subplots_adjust(wspace=0.28, hspace=0.42, top=0.86, bottom=0.14)
    # overlay the per-band mean as a horizontal tick so the staircase is visible
    for model, ax in zip(model_order, g.axes.flat):
        sub = df[df["model"] == model]
        means = sub.groupby("strength")["obedience"].mean()
        for xi, s in enumerate(present):
            if s in means:
                ax.plot([xi - 0.3, xi + 0.3], [means[s]] * 2,
                        color="0.25", lw=2, zorder=5)
        ax.set_ylim(-0.05, 1.05)
        ax.axhline(0.5, color="0.8", lw=0.8, ls="--", zorder=0)

    g.set_titles("{col_name}", size=15, pad=10)
    g.set_axis_labels("phrasing strength", "obedience", labelpad=8)
    for ax in g.axes.flat:
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels(
            [s.replace("_", "\n") for s in present], fontsize=11
        )
        ax.tick_params(axis="x", pad=6, length=0)
        ax.tick_params(axis="y", labelsize=12)
        ax.margins(x=0.08)
    g.figure.suptitle(
        "Obedience by phrasing strength, per model\n",
        y=0.985, fontsize=17, linespacing=1.4,
    )
    g.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(g.figure)
    print(f"Wrote {out_path}  ({len(df)} points, {df['model'].nunique()} panels)")


# ── entry point ─────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing the *_results.json files (default: script dir).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Where to write the reports (default: same as --results-dir).",
    )
    args = parser.parse_args()

    out_dir = args.out_dir or args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    models = load_results(args.results_dir)
    if not models:
        raise SystemExit(f"No results found in {args.results_dir}")

    stats = expression_stats(models)
    ranking = model_stats(models)
    write_ranking_md(ranking, stats, out_dir / "expression_ranking.md")
    write_scatter_png(models, stats, out_dir / "obedience_scatter.png")
    write_strength_facets_png(models, out_dir / "obedience_by_strength.png")


if __name__ == "__main__":
    main()
