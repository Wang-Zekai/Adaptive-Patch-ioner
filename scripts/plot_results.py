"""Recreate the Visual Genome quality–latency figure from the results CSV."""

import argparse
import csv
from html import escape
from math import ceil, floor, isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "baseline": ("Baseline", 9, -8),
    "fixed_detail": ("Fixed detail", 9, 14),
    "current_best": ("Previous best", 9, 6),
    "D_asymmetric": ("Quality", -9, -8),
    "G_selective_boundary": ("Balanced", 9, 4),
    "C_visual_dispersion": ("Efficient", 9, -8),
    "B_best_large_fallback": ("Large-target fallback", -9, -6),
    "size_only": ("Size-aware only", -9, 14),
    "boundary_only": ("Boundary–semantic only", 9, 4),
    "dual_memory_quality": ("Dual-memory Quality", 10, -6),
    "dual_memory_balanced": ("Dual-memory Balanced", -10, -8),
}
HIGHLIGHTS = {"baseline", "D_asymmetric", "G_selective_boundary", "C_visual_dispersion", "B_best_large_fallback"}
NEW_METHODS = {"dual_memory_quality", "dual_memory_balanced"}


def render(rows):
    """Return a standalone SVG including the Pareto frontier and exact tooltip values."""
    quality_counts = {int(row["quality_regions"]) for row in rows}
    timing_counts = {int(row["timing_regions"]) for row in rows}
    if len(quality_counts) != 1 or len(timing_counts) != 1:
        raise ValueError("Expected one shared quality and timing cohort in the CSV")
    quality_count = quality_counts.pop()
    timing_count = timing_counts.pop()
    points = [(row, float(row["mean_online_ms_per_region"]), float(row["CIDEr"])) for row in rows]
    if any(not (isfinite(ms) and isfinite(score) and ms > 0 and score >= 0) for _, ms, score in points):
        raise ValueError("Expected finite, positive latency and finite, nonnegative CIDEr")
    first_ms = 20 * floor(min(ms for _, ms, _ in points) / 20)
    last_ms = max(first_ms + 20, 20 * ceil(max(ms for _, ms, _ in points) / 20))
    first_score = floor(100 * min(score for _, _, score in points))
    last_score = ceil(100 * max(score for _, _, score in points))

    def x(value):
        return 76 + (value - first_ms) / (last_ms - first_ms) * 628

    def y(value):
        return 378 - (100 * value - first_score + 0.5) / (last_score - first_score + 1) * 276

    # Compute Pareto-optimal points (lower latency, higher CIDEr)
    pareto = []
    for row, ms, score in sorted(points, key=lambda item: (item[1], -item[2])):
        if not pareto or score > pareto[-1][2]:
            pareto.append((row, ms, score))

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 462" role="img" aria-labelledby="title desc">',
        '<title id="title">Visual Genome test quality and latency</title>',
        f'<desc id="desc">CIDEr scores for {quality_count:,} held-out regions versus online latency from the unified {timing_count:,}-region timing audit.</desc>',
        '<rect width="780" height="462" fill="#fff"/>',
        '<g font-family="system-ui, sans-serif" font-size="13" fill="#333f4d">',
        '<text x="32" y="36" font-size="22" font-weight="650" fill="#172338">Visual Genome test quality and latency</text>',
        f'<text x="32" y="61" fill="#53657a">{quality_count:,} held-out regions · unified {timing_count:,}-region online timing audit (RTX 4060)</text>',
    ]
    step_ms = 20 * max(1, ceil((last_ms - first_ms) / 140))
    for ms in range(first_ms, last_ms + 1, step_ms):
        position = x(ms)
        svg.extend(
            (f'<path d="M{position:.1f} 96 V378" stroke="#e6ebf0"/>',
             f'<text x="{position:.1f}" y="399" text-anchor="middle">{ms}</text>')
        )
    for tick in range(first_score, last_score + 1, max(1, ceil((last_score - first_score) / 6))):
        score = tick / 100
        position = y(score)
        svg.extend(
            (f'<path d="M76 {position:.1f} H704" stroke="#e6ebf0"/>',
             f'<text x="66" y="{position + 4:.1f}" text-anchor="end">{score:.2f}</text>')
        )
    svg.extend((
        '<path d="M76 96 V378 H704" fill="none" stroke="#95a3b3"/>',
        '<text x="390" y="434" text-anchor="middle">Mean inference time per region (ms)</text>',
        '<text x="22" y="237" text-anchor="middle" transform="rotate(-90,22,237)">CIDEr</text>',
    ))
    if len(pareto) > 1:
        coords = " ".join(f"{x(ms):.1f},{y(sc):.1f}" for _, ms, sc in pareto)
        svg.append(
            f'<polyline points="{coords}" fill="none" stroke="#c2410c" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.75"/>'
        )
    # Compact legend in bottom-right empty quadrant
    svg.extend((
        '<rect x="520" y="302" width="174" height="66" rx="6" fill="#fff" fill-opacity="0.92" stroke="#e6ebf0"/>',
        '<circle cx="536" cy="318" r="5" fill="#c2410c" stroke="#fff"/><text x="547" y="322" font-size="11" fill="#c2410c" font-weight="600">Dual-memory fusion (new)</text>',
        '<circle cx="536" cy="336" r="5" fill="#13675d" stroke="#fff"/><text x="547" y="340" font-size="11" fill="#13675d">Published presets</text>',
        '<circle cx="536" cy="354" r="4.5" fill="#65798e" stroke="#fff"/><text x="547" y="358" font-size="11" fill="#65798e">Ablation controls</text>',
    ))
    for row, ms, score in points:
        method = row["method_id"]
        label, dx, dy = LABELS.get(method, (row["method"], 8, -10))
        px, py = x(ms), y(score)
        if method in NEW_METHODS:
            color, radius, weight = "#c2410c", 6, ' font-weight="650"'
        elif method in HIGHLIGHTS:
            color, radius, weight = "#13675d", 5, ""
        else:
            color, radius, weight = "#65798e", 4.5, ""
        anchor = "end" if dx < 0 else "start"
        svg.extend((
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius}" fill="{color}" stroke="#fff" stroke-width="1.2">'
            f'<title>{escape(label)}: {score:.5f} CIDEr, {ms:.1f} ms</title></circle>',
            f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" font-size="11" fill="{color}"{weight}>{escape(label)}</text>',
        ))
    return "\n".join([*svg, "</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results" / "main_results.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "quality_latency.svg")
    args = parser.parse_args()
    try:
        with args.input.open(encoding="utf-8-sig", newline="") as stream:
            svg = render(list(csv.DictReader(stream)))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(svg, encoding="utf-8", newline="\n")
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
