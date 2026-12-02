"""Generate all crisp vector PDF figures for the revised LaTeX report in report/figures/."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = Path(os.environ.get("PATCH_IONER_ASSET_ROOT", ROOT)).resolve()
REPORT_DIR = Path(__file__).resolve().parent
FIG_DIR = REPORT_DIR / "figures"


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#1e293b",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return plt


def build_quality_latency_pdf():
    """Render streamlined 6-method Quality-Latency Pareto figure matching Table 1."""
    plt = setup_matplotlib()
    rows = {r["method_id"]: r for r in csv.DictReader((ROOT / "results/main_results.csv").open(encoding="utf-8-sig"))}

    core_specs = [
        ("baseline", "Patch-ioner baseline\n(0% crops)", "baseline", (8, -2), "left"),
        ("fixed_detail", "Fixed detail fusion\n(100% crops)", "visual", (-8, -14), "right"),
        ("G_selective_boundary", "Visual-space Balanced\n(60.8% crops)", "visual", (0, -19), "center"),
        ("D_asymmetric", "Visual-space Quality\n(100% crops)", "visual", (-8, -15), "right"),
        ("dual_memory_balanced", "Dual-memory Balanced\n(60.8% crops)", "ours", (-9, 4), "right"),
        ("dual_memory_quality", "Dual-memory Quality\n(100% crops)", "ours", (9, 2), "left"),
    ]

    points = []
    for mid, label, group, offset, ha in core_specs:
        r = rows[mid]
        points.append((mid, float(r["mean_online_ms_per_region"]), float(r["CIDEr"]), label, group, offset, ha))

    pareto = []
    for p in sorted(points, key=lambda x: (x[1], -x[2])):
        if not pareto or p[2] > pareto[-1][2]:
            pareto.append(p)

    fig, ax = plt.subplots(figsize=(5.5, 3.25))
    ax.grid(True, linestyle="-", linewidth=0.5, color="#e2e8f0", zorder=0)
    ax.set_axisbelow(True)

    # Pareto frontier
    px = [p[1] for p in pareto]
    py = [p[2] for p in pareto]
    ax.plot(px, py, linestyle="--", linewidth=1.7, color="#c2410c", alpha=0.88, zorder=2, label="Pareto frontier")

    cat_styles = {
        "baseline": ("#475569", 54, "s", "Single-view baseline", "normal"),
        "visual": ("#0f766e", 58, "o", "Visual-space fusion", "normal"),
        "ours": ("#c2410c", 76, "D", "Dual-memory fusion (ours)", "bold"),
    }
    plotted_cats = set()
    for mid, ms, sc, text, group, (dx, dy), ha in points:
        color, size, marker, cat, fw = cat_styles[group]
        lbl = cat if cat not in plotted_cats else None
        plotted_cats.add(cat)
        ax.scatter(ms, sc, s=size, c=color, marker=marker, edgecolors="white", linewidths=1.0, zorder=4, label=lbl)
        ax.annotate(
            text,
            xy=(ms, sc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight=fw,
            color=color,
            ha=ha,
            va="center",
            linespacing=1.15,
            zorder=5,
        )

    ax.set_xlim(434, 618)
    ax.set_ylim(0.345, 0.404)
    ax.set_xlabel("Mean single-region inference latency (ms, unified 96-region audit)", fontsize=8.8)
    ax.set_ylabel("Held-out CIDEr (5,000 regions)", fontsize=8.8)
    ax.tick_params(labelsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.8, framealpha=0.96)
    fig.tight_layout(pad=0.5)
    out = FIG_DIR / "quality_latency.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def build_budget_curves_pdf():
    """Render clean 3-round equal-budget crop curves with shared top legend and non-overlapping ticks."""
    plt = setup_matplotlib()
    import numpy as np
    r1_rows = list(csv.DictReader((ROOT / "results/crop_budget/round1_budget_comparison.csv").open(encoding="utf-8-sig")))
    r2_rows = list(csv.DictReader((ROOT / "results/crop_budget/round2_holdout_comparison.csv").open(encoding="utf-8-sig")))
    r3_rows = list(csv.DictReader((ROOT / "results/crop_budget/round3_holdout_comparison.csv").open(encoding="utf-8-sig")))

    budgets = [0.25, 0.50, 0.608, 0.75]
    x_pos = np.array([0.0, 1.0, 1.65, 2.35])  # Even visual spacing so 50, 60.8, 75 never collide!
    x_labels = ["25%", "50%", "60.8%", "75%"]

    def extract(rows, policy_col, score_col, mapping, extra_filter=None):
        out = {k: [] for k in mapping}
        for b in budgets:
            for k, pname in mapping.items():
                val = next(
                    float(r[score_col])
                    for r in rows
                    if abs(float(r["crop_rate" if "crop_rate" in r else "budget"]) - b) < 1e-4
                    and r[policy_col] == pname
                    and (extra_filter is None or extra_filter(r))
                )
                out[k].append(val)
        return out

    d1 = extract(r1_rows, "policy", "CIDEr", {"Area": "area_small_first", "Balanced": "balanced_risk", "Random": "random_expected"})
    d2 = extract(r2_rows, "method", "CIDEr", {"Area": "area", "Balanced": "balanced_risk", "Random": "random_expected"},
                 lambda r: r["allocation"] == "global")
    d3 = extract(r3_rows, "policy", "score", {"Area": "area", "Balanced": "balanced_risk", "Random": "random_expected"},
                 lambda r: r["allocation"] == "global" and r["metric"] == "cider")

    fig, axes = plt.subplots(1, 3, figsize=(5.8, 2.25))
    styles = {
        "Area": dict(color="#0f766e", linestyle="-", marker="o", markersize=4.2, linewidth=1.6, label="Area rule (small first)"),
        "Balanced": dict(color="#b45309", linestyle="--", marker="s", markersize=4.0, linewidth=1.4, label="Visual-space Balanced gate"),
        "Random": dict(color="#64748b", linestyle=":", marker=".", markersize=4.8, linewidth=1.3, label="Random (expected)"),
    }
    titles = [
        "Round 1 (5,000 regions)",
        "Round 2 (4,500 regions)",
        "Round 3 (3,200 regions)",
    ]
    for idx, (ax, data, title) in enumerate(zip(axes, (d1, d2, d3), titles)):
        for key in ("Area", "Balanced", "Random"):
            ax.plot(x_pos, data[key], **styles[key])
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=8.0)
        ax.tick_params(axis="y", labelsize=8.0)
        ax.set_xlabel("Regions cropped", fontsize=8.5)
        if idx == 0:
            ax.set_ylabel("CIDEr", fontsize=9.0)
        ax.grid(True, axis="y", linestyle="-", linewidth=0.5, color="#e2e8f0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.92], w_pad=1.1)
    out = FIG_DIR / "budget_curves.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def run_qualitative_predictions():
    """Run live model on VG images 2356028 & 2407820 and save exact predictions."""
    import yaml
    mpath = ASSET_ROOT / "data/vg_test_5000/manifest.json"
    data = json.loads(mpath.read_text(encoding="utf-8"))
    chosen = {}
    for r in data["regions"]:
        iid = str(r["image_id"])
        refs = " ".join(r["references"]).lower()
        if iid == "2356028" and "fan" in refs:
            chosen["fan"] = r
        elif iid == "2407820" and "stop sign" in refs:
            chosen["stop"] = r

    assert "fan" in chosen and "stop" in chosen, f"Missing target regions: {list(chosen)}"

    sys.path.insert(0, str(ROOT / "src"))
    from region_inference import RegionCaptioner
    from visual_features import image_rgb

    cfgs = yaml.safe_load((ROOT / "configs/adaptive.yaml").read_text(encoding="utf-8"))["methods"]
    rc = RegionCaptioner("cuda:0", fast_projection=True, kv_cache=True)

    preds = {}
    for key in ("fan", "stop"):
        r = chosen[key]
        img = image_rgb(mpath.parent / r["image_path"])
        w, h = img.size
        bx, by, bw, bh = r["bbox_xywh"]
        area_pct = (bw * bh) / (w * h) * 100.0
        preds[key] = {
            "region_id": r["region_id"],
            "image_id": r["image_id"],
            "image_path": r["image_path"],
            "bbox_xywh": r["bbox_xywh"],
            "image_size": [w, h],
            "area_pct": round(area_pct, 2),
            "references": r["references"],
            "methods": {},
        }
        for m in ("baseline", "current_best", "quality", "balanced", "dual_memory_quality", "dual_memory_balanced"):
            res = rc.predict(img, r["bbox_xywh"], cfgs[m])
            preds[key]["methods"][m] = {"caption": res["caption"], "crop": res["detail_active"]}
            print(f"[{key}] {m:22s} (crop={str(res['detail_active']):5s}): {res['caption']}")

    (FIG_DIR / "qualitative_predictions.json").write_text(json.dumps(preds, indent=2) + "\n", encoding="utf-8")


def build_qualitative_pdf():
    """Render clean uniform-height qualitative figure from VG images 2356028 & 2407820."""
    plt = setup_matplotlib()
    import matplotlib.patches as patches
    from PIL import Image

    mpath = ASSET_ROOT / "data/vg_test_5000/manifest.json"
    preds = json.loads((FIG_DIR / "qualitative_predictions.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1.0, 1.0, 0.14, 1.0, 1.0]})
    axes[2].axis("off")  # Clean visual separator between the two cases
    panels = [
        ("fan", 0, "Fan (0.6% box)", "Zoomed neighborhood"),
        ("stop", 3, "STOP sign (14.5% box)", "Zoomed neighborhood"),
    ]
    for key, col0, t_full, t_zoom in panels:
        r = preds[key]
        img = Image.open(mpath.parent / r["image_path"]).convert("RGB")
        W, H = img.size
        bx, by, bw, bh = r["bbox_xywh"]
        aspect = W / H  # Match each full image's exact aspect ratio so all 4 panels align top-to-bottom!

        ax_f = axes[col0]
        ax_f.imshow(img)
        ax_f.add_patch(patches.Rectangle((bx, by), bw, bh, linewidth=1.6, edgecolor="#facc15", facecolor="none"))
        ax_f.set_title(t_full, fontsize=8.2, fontweight="bold", pad=5)
        ax_f.set_xticks([])
        ax_f.set_yticks([])
        for sp in ax_f.spines.values():
            sp.set_edgecolor("#94a3b8")
            sp.set_linewidth(0.7)

        cx, cy = bx + bw / 2.0, by + bh / 2.0
        half_w = max(bw * 0.80, bh * 0.65 * aspect)
        half_h = half_w / aspect
        x0 = max(0, int(round(cx - half_w)))
        y0 = max(0, int(round(cy - half_h)))
        x1 = min(W, int(round(cx + half_w)))
        y1 = min(H, int(round(cy + half_h)))
        crop = img.crop((x0, y0, x1, y1))

        ax_z = axes[col0 + 1]
        ax_z.imshow(crop)
        ax_z.add_patch(patches.Rectangle((bx - x0, by - y0), bw, bh, linewidth=1.6, edgecolor="#facc15", facecolor="none"))
        ax_z.set_title(t_zoom, fontsize=8.2, pad=5)
        ax_z.set_xticks([])
        ax_z.set_yticks([])
        for sp in ax_z.spines.values():
            sp.set_edgecolor("#94a3b8")
            sp.set_linewidth(0.7)

    fig.tight_layout(w_pad=0.35)
    out = FIG_DIR / "qualitative_examples.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("predict", "plot", "all"), default="all")
    args = parser.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode in ("predict", "all"):
        run_qualitative_predictions()
    if args.mode in ("plot", "all"):
        build_quality_latency_pdf()
        build_budget_curves_pdf()
        build_qualitative_pdf()


if __name__ == "__main__":
    main()
