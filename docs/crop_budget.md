# Equal-budget crop selection

Does Adaptive Patch-ioner's Balanced gate choose better regions to crop than a simple size rule? We compared selectors at the same crop count on three image-disjoint samples from the Visual Genome DenseCap test split. Prioritizing smaller boxes by image-area fraction led Balanced by about 0.01 CIDEr on each sample. The visual and text-memory features tested in the learned selectors showed no consistent additional benefit over the area rule.

## Protocol

- The skip and crop actions share the Quality preset's full-image pooling, frozen Talk2DINO encoder, DeCap text memory, and decoder. The crop action adds a 1.2× crop resized to 518 × 518 and fuses its features using the same size-aware weights. Each selector only changes which regions take the crop action.
- Global comparisons rank regions within a sample and select an exact crop count. The area rule crops boxes with the smallest image-area fraction first. The patch-count rule prioritizes boxes with the fewest intersecting patches. Balanced ranks by its frozen pre-crop risk score. At the 60.8% point in round 1, this ranking exactly recovers its archived threshold decisions.
- CIDEr was computed with Stanford PTB tokenization and the same reference-document frequencies for both actions within each sample. Reported paired 95% intervals use 10,000 image-level bootstrap draws on the evaluated assignments. Exploratory comparisons are unadjusted for multiplicity. Round 3 includes ROUGE-L as a secondary metric.
- Round 1 reuses and checks the original 5,000-region test predictions and completes the skip endpoint. Round 2 develops lightweight selectors on round 1 and tests them on 4,500 new regions. Round 3 uses both earlier samples for development and tests frozen selectors on 3,200 new regions sampled without size quotas. The first two samples balance the three size groups.

## Main results at approximately 60.8% cropping

| Evaluation | Images / regions | Crops | Area CIDEr | Balanced CIDEr | Area − Balanced (95% interval) | Always crop CIDEr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Round 1 | 512 / 5,000 | 3,040 | 0.38805 | 0.37823 | +0.00982 [+0.00030, +0.01924] | 0.38869 |
| Round 2 | 448 / 4,500 | 2,736 | 0.37081 | 0.36100 | +0.00981 [+0.00172, +0.01816] | 0.37180 |
| Round 3 | 384 / 3,200 | 1,946 | 0.36373 | 0.35364 | +0.01009 [+0.00001, +0.02015] | 0.36633 |

Round 1 also includes a paired RTX 4060 Laptop GPU timing check with 96 regions and 58 crops per method. The area rule averaged 180.1 ms per region and Balanced averaged 183.2 ms. The area-minus-Balanced difference had a 95% interval of [−12.51, +6.45] ms. Timing includes encoding, pooling, text projection, and generation. The benchmark starts with the image in memory and a fixed assignment, and includes Balanced's risk-score computation. It excludes image reads, model load, and global sorting. The subsequent rounds compare crop counts.

## Learned selectors and limits

Round 2 tested a geometry-only gain predictor and a predictor with additional whole-image patch statistics. At the main budget, they scored 0.36688 and 0.36680 CIDEr against 0.37081 for the area rule. An additional comparison fixed the crop count within area deciles estimated on development data. The visual-feature increment over the geometry-only model in that comparison was −0.00283 CIDEr (95% interval [−0.01050, +0.00472]).

Round 3 tested a size-bin gain table and regularized predictors using geometry, target-to-context visual differences, and text-memory features. The reference labels for training were the per-region CIDEr gains between the two captioning actions on development images. The spatial and language selectors scored 0.36064 and 0.35817 CIDEr at the main budget. The language selector's difference from the area rule was −0.00556 (95% interval [−0.01321, +0.00197]). Neither selector had a clear gain in the within-area comparison or on ROUGE-L.

The area rule still misses crop gains. On round 3, 698 of its selected regions lost CIDEr after cropping and 476 regions it skipped would have gained CIDEr. Selecting with reference-caption scores after inference yields 0.45465 CIDEr at the same global budget. This oracle measures headroom between the two fixed actions and requires reference captions. The evidence supports the area rule as a strong baseline for this frozen captioner and Visual Genome protocol. It supports closing this line of learned-gate development with the features tested here.

## Aggregate records

| Round | Comparisons | Supporting files |
| --- | --- | --- |
| 1 | [Budget sweep](../results/crop_budget/round1_budget_comparison.csv) | [Diagnostics](../results/crop_budget/round1_diagnostics.json), [GPU timing](../results/crop_budget/round1_timing_summary.csv) |
| 2 | [Held-out sweep and area-matched checks](../results/crop_budget/round2_holdout_comparison.csv) | [Protocol](../results/crop_budget/round2_protocol.json), [diagnostics](../results/crop_budget/round2_diagnostics.json) |
| 3 | [Independent sweep, matched-area and exploratory per-image checks](../results/crop_budget/round3_holdout_comparison.csv) | [Protocol](../results/crop_budget/round3_protocol.json), [development transfers](../results/crop_budget/round3_development_transfer.csv), [diagnostics](../results/crop_budget/round3_diagnostics.json), [area-bin error counts](../results/crop_budget/round3_area_error_breakdown.csv) |

Round 1 records CIDEr differences relative to Balanced. Rounds 2 and 3 record differences relative to the area rule and retain the direction in the CSV column names. In all tables, the random selector reports an expectation at the specified count rather than a single sampled score.
