"""Reproduce dual-view DeCap memory-space fusion evaluation and paired timing audit."""

import _paths  # Make the shared source modules importable.

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from explore import stratified
from multiscale import clip_box, load_captioner
from multiscale_experiment import read_manifest
from refinement_cache import detail_key, original_key, signature
from refinement_features import RefinementFeatures
from region_inference import RegionCaptioner
from size_aware import detail_weight
from vg_metrics import paired_rows, score_predictions, write_csv
from visual_features import image_rgb


ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = Path(os.environ.get("PATCH_IONER_ASSET_ROOT", ROOT)).resolve()


def paired_cider_ci(rows, mode_a, mode_b, group="all", seed=20261126, draws=10000):
    """Image-clustered paired bootstrap 95% CI for CIDEr(mode_a) - CIDEr(mode_b)."""
    modes, ids = paired_rows(rows)
    selected = [k for k in ids if group == "all" or modes[mode_b][k]["area_group"] == group]
    images = sorted({modes[mode_b][k]["image_id"] for k in selected})
    pos = {img: i for i, img in enumerate(images)}
    idx = [pos[modes[mode_b][k]["image_id"]] for k in selected]
    counts = np.bincount(idx, minlength=len(images))
    deltas = np.array([modes[mode_a][k]["CIDEr"] - modes[mode_b][k]["CIDEr"] for k in selected], dtype=np.float64)
    totals = np.bincount(idx, weights=deltas, minlength=len(images))
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(images), np.full(len(images), 1.0 / len(images)), size=draws)
    reps = (weights @ totals) / (weights @ counts)
    lo, hi = np.quantile(reps, (0.025, 0.975))
    return float(deltas.mean()), float(lo), float(hi)


def _load_or_extract_features(records, paths, cache_dir, captioner):
    """Load precomputed visual features if available, else extract them once with frozen DINOv2."""
    ids = [r["region_id"] for r in records]
    keys = {
        "orig_off": original_key({"method": "official"}),
        "orig_res": original_key({"method": "residual", "residual": 0.25}),
        "det_ovsem": detail_key([1.2, 518, False, {"method": "overlap_semantic"}]),
    }

    def cache_file(key):
        prefix = key.partition(":")[0]
        return cache_dir / f"{prefix}_{signature(key)[:24]}.pt"

    sig_files = sorted(cache_dir.glob("signals_*.pt")) if cache_dir and cache_dir.is_dir() else []
    if cache_dir and sig_files and all(cache_file(k).is_file() for k in keys.values()):
        loaded = {name: torch.load(cache_file(k), map_location="cpu", weights_only=True) for name, k in keys.items()}
        sig_tbl = torch.load(sig_files[0], map_location="cpu", weights_only=True)
        return (
            torch.stack([loaded["orig_off"][rid] for rid in ids]),
            torch.stack([loaded["orig_res"][rid] for rid in ids]),
            torch.stack([loaded["det_ovsem"][rid] for rid in ids]),
            {k: torch.tensor([sig_tbl[rid][k] for rid in ids], dtype=torch.float32) for k in sig_tbl[ids[0]]},
        )

    visual = RefinementFeatures(captioner, batch_size=8)
    size = captioner.model.resize_dim
    by_image = defaultdict(list)
    for rec in records:
        by_image[rec["image_id"]].append(rec)

    orig_off, orig_res, det_ovsem, sig_tbl = {}, {}, {}, {}
    with torch.inference_mode():
        for img_recs in by_image.values():
            img = image_rgb(paths[img_recs[0]["region_id"]])
            patches, shape = visual.encode([visual.transform(img, size)])
            for rec in img_recs:
                rid = rec["region_id"]
                box = clip_box(rec["bbox_xywh"], img.size)
                sig_tbl[rid] = visual.get_geometry_signals(img, box)
                orig_off[rid] = visual.pool_original_variant(patches, shape, img, box, {"method": "official"})[0].cpu()
                orig_res[rid] = visual.pool_original_variant(
                    patches, shape, img, box, {"method": "residual", "residual": 0.25}
                )[0].cpu()
                t_crop, target = visual.prepare_refined_detail(img, box, 1.2, 518, "square")
                z_patches, z_shape = visual.encode([t_crop])
                area = box.w * box.h / (img.width * img.height)
                det_ovsem[rid] = visual.pool_variant(
                    z_patches, target, z_shape, {"method": "overlap_semantic"}, area_fraction=area
                )[0].cpu()
    return (
        torch.stack([orig_off[rid] for rid in ids]),
        torch.stack([orig_res[rid] for rid in ids]),
        torch.stack([det_ovsem[rid] for rid in ids]),
        {k: torch.tensor([sig_tbl[rid][k] for rid in ids], dtype=torch.float32) for k in sig_tbl[ids[0]]},
    )


@torch.inference_mode()
def run_quality_eval(manifest_path, cache_dir, output_csv, *, batch_size=16, decode_bs=64, device="cuda:0"):
    t0 = perf_counter()
    data, paths, sha = read_manifest(manifest_path, manifest_path.parent)
    records = data["regions"]
    rc = RegionCaptioner(device, fast_projection=True, kv_cache=True)
    O_off, O_res, D_ovsem, signals = _load_or_extract_features(records, paths, cache_dir, rc.captioner)
    area = signals["area_fraction"]
    base_cfg = {"weight_rule": "piecewise", "size_signal": "mixed_support", "limits": [0.24, 0.58], "weights": [0.3, 0.8, 0.5]}
    w = detail_weight(base_cfg, signals)

    V_quality = O_res * (1 - w[:, None]) + D_ovsem * w[:, None]
    V_norm = F.normalize(O_res, dim=-1) * (1 - w[:, None]) + F.normalize(D_ovsem, dim=-1) * w[:, None]
    thr_608 = float(torch.quantile(area, 0.608).item())
    V_area608 = torch.where((area < thr_608)[:, None], V_quality, O_res)

    def proj_single(vecs):
        return torch.cat([rc._project_single(vecs[s : s + batch_size]).cpu() for s in range(0, len(vecs), batch_size)])

    def proj_dual(gamma=0.5, area_thr=None):
        out = []
        for s in range(0, len(O_res), batch_size):
            e = s + batch_size
            so = rc._cosine_sims(O_res[s:e])
            sd = rc._cosine_sims(D_ovsem[s:e])
            wb = w[s:e].to(rc.device)[:, None]
            sims = (1.0 - gamma) * ((1.0 - wb) * so + wb * sd) + gamma * torch.maximum(so, sd)
            if area_thr is not None:
                ar = area[s:e].to(rc.device)[:, None]
                sims = torch.where(ar < area_thr, sims, so)
            out.append(rc._project_from_sims(sims, tau=0.01).cpu())
        return torch.cat(out)

    prefixes = {
        "baseline": proj_single(O_off),
        "D_asymmetric": proj_single(V_quality),
        "2A_norm_lerp": proj_single(V_norm),
        "4_area608_quality": proj_single(V_area608),
        "1C_max_g0p4": proj_dual(gamma=0.4),
        "1C_max_g0p5": proj_dual(gamma=0.5),
        "1C4_area608_max_g0p5": proj_dual(gamma=0.5, area_thr=thr_608),
    }

    rows = []
    for name, pref in prefixes.items():
        caps = []
        for s in range(0, len(pref), decode_bs):
            caps.extend(rc._decode_prefixes(pref[s : s + decode_bs].to(rc.device)))
        for rec, cap in zip(records, caps, strict=True):
            rows.append({
                "mode": name, "region_id": rec["region_id"], "image_id": rec["image_id"],
                "image_path": rec["image_path"], "bbox_xywh": rec["bbox_xywh"],
                "area_group": rec["area_group"], "references": rec["references"], "caption": cap.strip(),
            })

    scored = score_predictions(
        {"rows": rows, "metadata": {"manifest_sha256": sha}},
        ("CIDEr", "BLEU", "ROUGE_L", "METEOR"),
        "ptb",
    )
    summary_all = sorted((r for r in scored["summary"] if r["area_group"] == "all"), key=lambda r: -r["CIDEr"])
    by_group = {(r["mode"], r["area_group"]): r["CIDEr"] for r in scored["summary"]}

    out_rows = []
    for r in summary_all:
        m = r["mode"]
        db, blo, bhi = paired_cider_ci(scored["rows"], m, "baseline")
        dq, qlo, qhi = paired_cider_ci(scored["rows"], m, "D_asymmetric")
        rel_b = (r["CIDEr"] / by_group["baseline", "all"] - 1.0) * 100.0
        out_rows.append({
            "mode": m, "CIDEr": r["CIDEr"],
            "BLEU_1": r["BLEU_1"], "BLEU_2": r["BLEU_2"], "BLEU_3": r["BLEU_3"], "BLEU_4": r["BLEU_4"],
            "ROUGE_L": r["ROUGE_L"], "METEOR": r["METEOR"],
            "rel_gain_vs_baseline_pct": rel_b,
            "delta_vs_baseline": db, "ci95_vs_baseline_lo": blo, "ci95_vs_baseline_hi": bhi,
            "delta_vs_quality": dq, "ci95_vs_quality_lo": qlo, "ci95_vs_quality_hi": qhi,
            "CIDEr_small": by_group[m, "small"], "CIDEr_medium": by_group[m, "medium"], "CIDEr_large": by_group[m, "large"],
        })
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output_csv, out_rows)
    print(f"Wrote {len(out_rows)} methods on {len(records)} regions to {output_csv} ({perf_counter() - t0:.1f}s)")


@torch.inference_mode()
def run_timing_audit(manifest_path, output_json, *, sample_size=48, multi_images=20, device="cuda:0"):
    data, paths, _ = read_manifest(manifest_path, manifest_path.parent)
    records = data["regions"]
    sample = stratified(records, sample_size, 20261126 + 3)
    methods_cfg = yaml.safe_load((ROOT / "configs/adaptive.yaml").read_text(encoding="utf-8"))["methods"]

    rc = RegionCaptioner(device, fast_projection=True, kv_cache=True)
    img0 = image_rgb(paths[sample[0]["region_id"]])
    methods = [
        ("upstream_baseline", methods_cfg["baseline"], False, False),
        ("upstream_quality", methods_cfg["quality"], False, False),
        ("fast_baseline", methods_cfg["baseline"], True, True),
        ("fast_quality", methods_cfg["quality"], True, True),
        ("dual_memory_quality", methods_cfg["dual_memory_quality"], True, True),
        ("dual_memory_balanced", methods_cfg["dual_memory_balanced"], True, True),
    ]
    for _, cfg, fp, kv in methods:
        rc.fast_projection, rc.kv_cache = fp, kv
        rc.predict(img0, sample[0]["bbox_xywh"], cfg)
        if not fp:
            torch.cuda.empty_cache()

    times, peaks, crops, caps = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for idx, rec in enumerate(sample):
        img = image_rgb(paths[rec["region_id"]])
        offset = idx % len(methods)
        for name, cfg, fp, kv in methods[offset:] + methods[:offset]:
            rc.fast_projection, rc.kv_cache = fp, kv
            res = rc.predict(img, rec["bbox_xywh"], cfg)
            times[name].append(res["inference_ms"])
            peaks[name].append(res["peak_allocated_mib"])
            crops[name].append(int(res["detail_active"]))
            caps[name].append(res["caption"])
            if not fp:
                torch.cuda.empty_cache()

    rc.fast_projection, rc.kv_cache = True, True
    torch.cuda.empty_cache()
    by_img = defaultdict(list)
    for rec in records:
        by_img[rec["image_id"]].append(rec)
    img_ids = sorted(by_img)[:multi_images]
    total_regs = sum(len(by_img[i]) for i in img_ids)
    batch_summary = {}
    for label, key in (("batch_fast_baseline", "baseline"), ("batch_dm_quality", "dual_memory_quality"), ("batch_dm_balanced", "dual_memory_balanced")):
        tot_ms, max_peak = 0.0, 0.0
        for iid in img_ids:
            recs = by_img[iid]
            out = rc.predict_image(image_rgb(paths[recs[0]["region_id"]]), [r["bbox_xywh"] for r in recs], methods_cfg[key])
            tot_ms += sum(r["inference_ms"] for r in out)
            max_peak = max(max_peak, out[0]["peak_allocated_mib"])
        batch_summary[label] = {"mean_ms_per_region": tot_ms / total_regs, "peak_mib": max_peak, "regions": total_regs, "images": len(img_ids)}

    up_base = mean(times["upstream_baseline"])
    report = {
        "single_region_48_interleaved": {
            name: {
                "mean_ms": mean(times[name]),
                "median_ms": median(times[name]),
                "vs_upstream_baseline_pct": (mean(times[name]) / up_base - 1.0) * 100.0,
                "speedup_vs_upstream_baseline": up_base / mean(times[name]),
                "crop_rate_pct": mean(crops[name]) * 100.0,
                "peak_allocated_mib": max(peaks[name]),
            }
            for name, _, _, _ in methods
        },
        "multi_region_20imgs": batch_summary,
        "parity": {
            "baseline_pct": mean(a == b for a, b in zip(caps["fast_baseline"], caps["upstream_baseline"])) * 100.0,
            "quality_pct": mean(a == b for a, b in zip(caps["fast_quality"], caps["upstream_quality"])) * 100.0,
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote paired timing audit to {output_json}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("test", "timing", "all"), default="all")
    parser.add_argument("--manifest", type=Path, default=ASSET_ROOT / "data/vg_test_5000/manifest.json")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional cached refinement feature directory")
    parser.add_argument("--results-csv", type=Path, default=ROOT / "results/dual_memory_results.csv")
    parser.add_argument("--timing-json", type=Path, default=ROOT / "results/dual_memory_timing.json")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.stage in ("test", "all"):
        run_quality_eval(args.manifest, args.cache_dir, args.results_csv, device=args.device)
    if args.stage in ("timing", "all"):
        run_timing_audit(args.manifest, args.timing_json, device=args.device)


if __name__ == "__main__":
    main()
