# Dual-View DeCap Memory-Space Fusion & Accelerated Inference

This study systematically explored three training-free improvement directions on top of Adaptive Patch-ioner's frozen Talk2DINO + DeCap pipeline:

1. **Direction 1 — DeCap Memory Retrieval & Dual-View Memory-Space Fusion** (temperature calibration, Top-K sparse truncation, hubness debiasing, contextual memory reweighting, and dual-view similarity fusion).
2. **Direction 2 — Foreground–Background Contrastive Pooling & Fusion Geometry** (L2-normalized / SLERP fusion, core-anchor / iterative medoid / self-affinity pooling, patch-level outer-ring background suppression, and DINOv2 last-block `[CLS]` self-attention guidance).
3. **Direction 4 — Pareto-Optimal Area Gating & Zero-Loss Online Inference Acceleration** (combining the area-fraction selector from [docs/crop_budget.md](crop_budget.md) with zero-copy `inv_norms` memory projection, KV-cache greedy decoding, and multi-region per-image shared full-image encoding).

All pretrained weights, the full 591,753-entry DeCap text memory bank, and the GPT-2 decoder remain completely frozen.

## Method: Dual-View Optimistic Memory-Space Fusion (`dual_memory_quality` / `dual_memory_balanced`)

Previously, Adaptive Patch-ioner linearly interpolated the unnormalized original and cropped DINOv2 region vectors before querying DeCap memory:
$q_{\text{vis}} = (1 - w) q_{\text{orig}} + w q_{\text{det}}$. When the global context view and the zoomed detail view disagree or one view is degraded, linear averaging in visual space blurs both signals before retrieval.

Instead, **Dual-View Memory-Space Fusion** computes cosine similarities against the full text memory bank for both views separately—$s^{\text{orig}}_i = \hat{q}_{\text{orig}}^\top \hat{m}_i$ and $s^{\text{det}}_i = \hat{q}_{\text{det}}^\top \hat{m}_i$—and fuses them directly in text-memory similarity space with a single symmetric parameter $\gamma = 0.5$:

$$s_i = (1 - \gamma)\big[(1 - w) s^{\text{orig}}_i + w s^{\text{det}}_i\big] + \gamma \max\!\big(s^{\text{orig}}_i, s^{\text{det}}_i\big)$$

followed by the unchanged DeCap softmax projection ($\tau = 0.01$) and greedy GPT-2 decoding.

### Zero-Loss Inference Acceleration

Upstream `Im2TxtProjector.project` re-normalizes the entire `[591753, 768]` FP32 memory matrix on every region call, allocating a temporary 1.82 GB GPU tensor each time (`4,103 MiB` peak allocated VRAM). Precomputing only the 1D vector of inverse norms $\text{inv\_norm}_i = \|m_i\|_2^{-1}$ (**2.3 MB**) enables mathematically equivalent FP32 cosine lookup via `(q @ M.T) * inv_norms`, combined with exact KV-cached greedy decoding (`use_cache=True`) and a `predict_image(image, bboxes, config)` API that encodes each image once for multi-region captioning.

## Validation Selection (`vg_val_1000`: 1,000 regions, 128 images, Stanford PTB)

All hyperparameter screening and direction selection were conducted strictly on `vg_val_1000` before evaluating on the unseen `vg_test_5000` split:

| Direction / Method | Val CIDEr ↑ | Δ vs. Quality (95% CI) | Small | Medium | Large | ROUGE-L |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Baseline | 0.34655 | −0.04982 [−0.08202, −0.01802] | 0.2834 | 0.3235 | 0.4329 | 0.1951 |
| Previous best (`current_best`) | 0.38985 | −0.00652 | 0.3033 | 0.3644 | 0.5021 | 0.2038 |
| Quality (`D_asymmetric`) | 0.39637 | — | 0.3165 | 0.3826 | 0.4902 | 0.2062 |
| Dir 2: Norm-aligned fusion (`2A_norm_lerp`) | 0.39929 | +0.00292 | 0.3115 | 0.3818 | 0.5048 | 0.2068 |
| Dir 2: Ring-contrastive max (`2_det_rc_pure_max_05`) | 0.40203 | +0.00566 | 0.3380 | 0.3629 | 0.5055 | 0.2064 |
| Dir 1D: Small-box global prior (`1D_global_small_0p03`) | 0.40129 | +0.00492 | 0.3311 | 0.3828 | 0.4902 | 0.2075 |
| Dir 1B: Hubness debiasing (`1B_hub_0p2`) | 0.40298 | +0.00661 | 0.3097 | 0.3898 | 0.5097 | 0.2078 |
| Dir 1A: Adaptive soft temperature (`1A_tau_adapt_soft_small`) | 0.40444 | +0.00807 | 0.3467 | 0.3766 | 0.4902 | 0.2084 |
| **Dir 1C: Dual-view max (`1C_max_g0p5`, 1 param)** | **0.41992** | **+0.02356 [+0.00434, +0.04271]** | **0.3333** | **0.4110** | **0.5156** | **0.2098** |
| Dir 1C: Dual-view max + adaptive τ (`1C_max_g0p4_tadapt`) | 0.42335 | +0.02698 [+0.00769, +0.04731] | 0.3459 | 0.4054 | 0.5190 | 0.2102 |
| Dir 1C: Dual-view max + conf mod (`1C_max_g0p5_conf3`) | 0.42751 | +0.03115 [+0.01047, +0.05173] | 0.3172 | 0.4313 | 0.5344 | 0.2100 |

Direction 1C showed a smooth, monotonic plateau across $\gamma \in [0.30, 0.65]$ with statistically significant paired validation gains over `Quality`, clearly outperforming Direction 2's pooling variants.

## Held-Out Final Test Results (`vg_test_5000`: 5,000 regions, 512 images, Stanford PTB)

Full table in [results/dual_memory_results.csv](../results/dual_memory_results.csv). Paired 95% confidence intervals use 10,000 image-clustered bootstrap draws (`seed=20261126`).

| Method | Crop Rate | CIDEr ↑ | Gain vs. Baseline | Δ vs. Quality (95% CI) | Small | Medium | Large | BLEU-4 | ROUGE-L | METEOR |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.0% | 0.35070 | — | −0.03800 [−0.05278, −0.02295] | 0.2653 | 0.3247 | 0.4622 | 0.01465 | 0.1921 | 0.1109 |
| Published Balanced | 60.8% | 0.37823 | +7.85% | −0.01046 | 0.3178 | 0.3520 | 0.4649 | 0.01642 | 0.2004 | 0.1168 |
| Dir 2: Norm-aligned (`2A_norm_lerp`) | 100.0% | 0.38798 | +10.63% | −0.00071 [−0.00440, +0.00290] | 0.3278 | 0.3604 | 0.4758 | 0.01618 | 0.2048 | 0.1203 |
| Area rule (`4_area608_quality`) | 60.8% | 0.38805 | +10.65% | −0.00064 [−0.00990, +0.00886] | 0.3303 | 0.3587 | 0.4752 | 0.01653 | 0.2034 | 0.1192 |
| Published Quality (`D_asymmetric`) | 100.0% | 0.38870 | +10.84% | — | 0.3303 | 0.3623 | 0.4736 | 0.01607 | 0.2047 | 0.1200 |
| Dir 1C + conf mod (`1C_max_g0p5_conf3`) | 100.0% | 0.39176 | +11.71% | +0.00306 [−0.00794, +0.01464] | 0.3128 | 0.3793 | 0.4833 | 0.01756 | 0.2025 | 0.1185 |
| Dir 1C + adapt τ (`1C_max_g0p4_tadapt`) | 100.0% | 0.39186 | +11.74% | +0.00316 [−0.00684, +0.01345] | 0.3219 | 0.3777 | 0.4760 | 0.01625 | 0.2049 | 0.1194 |
| **`dual_memory_balanced` (Dir 1+4)** | **60.8%** | **0.39318** | **+12.11%** | **+0.00449 [−0.00743, +0.01636]** | **0.3294** | **0.3750** | **0.4752** | **0.01728** | **0.2034** | **0.1192** |
| **`dual_memory_quality` (Dir 1)** | **100.0%** | **0.39570** | **+12.83%** | **+0.00701 [−0.00304, +0.01720]** | **0.3294** | **0.3788** | **0.4790** | **0.01705** | **0.2045** | **0.1199** |

The simplest single-parameter variant (`dual_memory_quality`, $\gamma = 0.5$) generalized best to the 5,000-region held-out split, reaching **0.39570 CIDEr (+12.83% over baseline)**—and its 60.8%-crop area-gated counterpart (`dual_memory_balanced`) reached **0.39318 CIDEr**, outperforming always-crop `Quality` (`0.38870`) while skipping 39.2% of crops.

## Paired Online Latency, Peak VRAM, and Parity Audit (RTX 4060 Laptop GPU)

Measured via an interleaved 48-region paired audit on `vg_test_5000` (excluding model load and image reads, rotating method order per region; raw JSON in [results/dual_memory_timing.json](../results/dual_memory_timing.json)):

| Method | Single-Region Mean | Median | vs. Upstream Baseline | Peak Allocated VRAM | Exact FP32 Parity |
| --- | ---: | ---: | ---: | ---: | ---: |
| `upstream_baseline` | 1036.85 ms | 769.31 ms | — | 4,105.4 MiB | reference |
| `upstream_quality` | 1392.06 ms | 885.25 ms | +34.3% | 4,093.2 MiB | reference |
| `fast_baseline` | 998.69 ms | 1103.45 ms | −3.7% | 2,400.8 MiB | **100.0% (48/48)** |
| `fast_quality` | 1247.06 ms | 1310.45 ms | +20.3% | 2,404.8 MiB | **100.0% (48/48)** |
| **`dual_memory_quality`** | **1121.36 ms** | **626.49 ms** | **+8.2%** (−19.4% vs. Quality) | **2,404.8 MiB (−41.4%)** | exact FP32 |
| **`dual_memory_balanced`** | **929.82 ms** | **514.71 ms** | **−10.3%** (−33.2% vs. Quality) | **2,404.8 MiB (−41.4%)** | exact FP32 |

In multi-region per-image inference (`RegionCaptioner.predict_image`, evaluated on 183 regions across 20 test images), sharing the full-image DINOv2 pass further reduced mean latency to **367.85 ms/region** (`dual_memory_balanced`, 2,820 MiB peak) and **485.37 ms/region** (`dual_memory_quality`, 2,820 MiB peak).

## Usage & Reproduction

```bash
python scripts/evaluate.py --config configs/adaptive.yaml --method dual_memory_quality --image assets/examples/dog-frisbee.jpg --bbox 50 50 200 150
python scripts/evaluate.py --config configs/adaptive.yaml --method dual_memory_balanced --image assets/examples/dog-frisbee.jpg --bbox 50 50 200 150

# Reproduce the 5,000-region test table and interleaved paired timing audit
python experiments/dual_memory_eval.py --stage all
```
