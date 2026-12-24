# XRayInsight AI — critical prepublication audit

**Scope.** Internal computational review of a frozen CheXpert DenseNet-121, NIH pilot, original study archive and separate aggregate release. No new training, clinical adjudication, peer review or institutional endorsement. Original source revision 92a3035. The original checkout and its archive are private.

## Evidence and reconciliation

The original repository contained one commit. Its 110 tracked files matched HEAD and corresponding ZIP members byte for byte. The working research cache matched the original. The verified shard SHA-256 is 3858703cdbd0a4bb781818046b144388c18cce39827a36cd46b6c6f7f906f89d. The verified model SHA-256 is 1a914ae802170187a4852e594708206c12468eeeefd66aa4e8e26141649d61a4. These are integrity fingerprints, not publisher signatures.

The model catalogue maps densenet121-res224-chex to the Stanford CheXpert release. Only 11 named outputs of 18 were used. The loader accepts the pinned file, restricts deserialisation and strictly copies parameters into the architecture with automatic sigmoid and operating-point transforms disabled. Evaluation mode freezes batch statistics. Direct classifier weights times pooled features plus bias reproduced all named scores after one sigmoid. No NIH-trained or pooled checkpoint was selected. Cross-institution patient linkage and previous selection on NIH cannot be excluded.

## Classification

The pinned timm test shard 0 contains 2,560 rows. Replaying NumPy PCG64 seed 412 on row indices and retaining the first eligible AP or PA record per patient key reproduced 162 selections (109 PA and 53 AP). Every selected file matched its shard bytes, view, report tags and applicable boxes. The quality checks required nonconstant 1024-square grayscale images and unique decoded pixels. The cap of 200 did not bind. The remaining 2,398 rows were repeat visits. This is one convenience shard.

Separate target sampling takes the first eligible boxed label per distinct patient in the same permutation up to 15, then cycles the seven shared labels for 15 additional distinct patients in classification order. The 30 selected patients all occur in classification, with 19 identical images and 11 other visits. This gives 173 radiographs and 162 patient keys. Three explanations per target produce 90 primary maps. Only 15 targets have boxes, giving 45 correlated comparisons.

The raw score CSV contains no ground truth. The recheck rebuilt binary references from the shard, verified the private case-label join and matched 1,134 scores. Absent tags are weak negatives. No explicit uncertain or missing references occurred. This encoding cannot distinguish unmentioned disease from true absence. Recall increments times grouped precision give AP. Tied score groups and trapezoidal ROC integration reproduced each class and the unweighted macro means, AUROC 0.669915 and AP 0.204956. Threshold confusion counts, sensitivity, specificity, precision and F1 also matched. Source thresholds are exploratory and uncalibrated on NIH.

See [class results](../results/tables/verified.csv) for prevalence and 95% patient bootstrap intervals. Seed 412 gave 1,000 valid draws except consolidation (998). The original minimum of five observations per side withholds intervals for edema and pneumonia. Edema AUROC 0.984 comes from two positives. A high rank with two positives is fragile. AP depends on prevalence, so comparisons across findings require care. Macro scores equally weight the rare classes.

## Explanation implementation

The output coordinate is selected by label metadata. Explanations target logits. The perturbation evaluator measures sigmoid scores. No score threshold or class argmax changes a target. The final ReLU feature grid is 7 by 7. Its logit gradient is the class weight divided by 49. Independent channel recombination and half-pixel bilinear interpolation matched stored CAM maps. The Grad-CAM++ calculation is the gradient-power approximation with a fixed 1e-6 denominator term. It is not exact higher-order differentiation. The 1024-square inputs have no crop offset. Source box coordinates are top-left x, y, width, height. Pixel-centre mapping, mask union, peak, energy and top-20% overlap were checked.

The primary rank is descending mean of positive pixels in each non-overlapping 32-square cell, with deterministic row-major ties. A second implementation used inverse permutations, vectorised masks and batched predictions. It matched the original blur scores, including seed 412 plus pair offset, to 1e-5 absolute tolerance. Deletion starts from the original and insertion from the replacement. Both use the same permutation, eight samples at k/7 and trapezoids. All 264 original AUCs were checked including three secondary grey-reference pairs. A synthetic known-region test checks direction and endpoints.

Private logs were reconciled with exported experiment rows. Checks included 270 stability comparisons, SSIM, 45 box rows, numerical completeness, timings and summary arithmetic. Regenerated classification and study summary CSVs were byte-identical. Measured runtime depends on host load. The original 19 agreements and 11 disagreements use source thresholds and weak labels. A three-case head reset is limited, and residual map similarity after reset weakens model-specific claims.

## Numerical and perturbation findings

See [sensitivity analysis](sensitivity.md), [ten-order contrasts](../results/tables/random_summary.csv) and [integration summary](../results/tables/ig_summary.csv). All sensitivity tests are post hoc. No original endpoint or parameter was replaced. The new tests distinguish signed pooling from clipping and compare replacement choices. Findings apply only to this cohort and operator.

## Presentation corrections and release boundary

The static ROC renderer now connects retained points linearly, avoiding artificial steps when intermediate vertices have been dropped. The original raster was unchanged on these scores. The dashboard PR renderer now uses the descending-recall step convention. AP is computed from recall increments. The archive keeps the original single-order study and reports repeated controls separately. The active integration setting survives navigation. Demo screenshots and imaging panels use the credited CC0 sample. Figure 16 and the raw study archive are private. Figure 17 aggregates the new sensitivity checks.

The original Git history and export allowed individual scores, timings, pair identifiers and curves. Those records are excluded as a privacy precaution. The release uses fresh history, explicit file selection, aggregate-only study downloads and ignore rules for regenerated raw files. No original NIH images, per-case references, annotation files, weights, virtual environments or uploaded scans are included. Session exports still contain user-selected image pixels and must be protected. See [third-party notices](../THIRD_PARTY_NOTICES.md). Citations were checked against publication records or author manuscripts. Source study claims remain the responsibility of their authors.

## Decision boundaries

GO for a descriptive computational pilot, qualified portfolio and CV descriptions and the isolated aggregate repository. NO-GO for claiming validated explanation faithfulness, clinical interpretation or production hosting. A larger independent sample, prespecified integration tolerance, varied replacement operators and stronger model-randomisation checks are needed. No Linux cloud runtime, concurrency, real-device mobile testing or patient-level independence across institutions is certified.

## Verification environment

Apple Silicon, Python 3.11, Torch 2.8 CPU. The private test run recorded 36 passes, no failures and no skips. The 16 SourceChangeWarnings come from historical PyTorch source metadata. They remain visible. New tests protect the aggregate ZIP boundary and verify ranking direction with a known-region probe. The public package runs the same suite against aggregate data. Patient-level tests require separate authorised acquisition.

Reviewed sources include the upstream TorchXRayVision catalogue and licence, provider attribution guidance, the derivative data card and CC0 record. The nine academic entries were cross-checked using original proceedings records or corresponding manuscripts. The Grad-CAM++ conference title differs from the preprint. The bibliography uses the WACV title. No private training records, publisher-signed weight digest, upstream per-image identity crosswalk or external clinical validation were available.

## Reconstructed classification endpoints

| Finding | Tagged | Untagged | Prevalence | AUROC (95% CI) | AP (95% CI) |
|---|---:|---:|---:|---:|---:|
| Atelectasis | 23 | 139 | 14.20% | 0.6034 (0.490–0.721) | 0.1781 (0.113–0.289) |
| Cardiomegaly | 10 | 152 | 6.17% | 0.7599 (0.613–0.893) | 0.3021 (0.081–0.593) |
| Consolidation | 6 | 156 | 3.70% | 0.5235 (0.229–0.829) | 0.0551 (0.017–0.186) |
| Edema | 2 | 160 | 1.23% | 0.9844 (withheld) | 0.3667 (withheld) |
| Effusion | 16 | 146 | 9.88% | 0.7046 (0.571–0.821) | 0.2368 (0.112–0.468) |
| Pneumonia | 4 | 158 | 2.47% | 0.4858 (withheld) | 0.0288 (withheld) |
| Pneumothorax | 14 | 148 | 8.64% | 0.6279 (0.450–0.806) | 0.2671 (0.094–0.533) |

## Sensitivity results

The mean target score increased from 0.436 on original inputs to 0.667 after full blur. In 21 of 30 pairs the endpoint rose. Insertion starts from this already elevated score. Replacing regions can introduce edges and alter texture, so curve direction describes a relative ordering under this operator. It cannot establish which anatomy caused the prediction.

The 16-step positive IG ranking discards negative mass averaging 50.5% of total absolute attribution per map. IG explains a zero-reference logit difference while the primary curves replace regions by blur and measure sigmoid scores. In Grad-CAM++ the fixed stabiliser exceeded the unstabilised denominator for 55.2% of positive-gradient channel entries. This approximation suppresses small gradients and loses negative channel evidence. Grad-CAM averaged 11.8 zero-valued cells, resolved in row-major order. These mechanisms may affect rankings. No observed contrast isolates a single cause.

With ten fresh random permutations per pair, mean random deletion was 0.5622 (across-seed SD 0.0070) and insertion was 0.5558 (SD 0.0083). Matched differences below subtract each pair’s ten-order mean. Intervals are descriptive 95% percentiles of 10,000 pair resamples, conditional on the orders. The sample size is 30, not 300.

Grad-CAM deletion −0.0770 [−0.1097, −0.0468], insertion +0.0668 [+0.0370, +0.1002].
Grad-CAM++ deletion +0.0167 [−0.0155, +0.0541], insertion −0.0277 [−0.0639, +0.0052].
Positive IG deletion +0.0261 [−0.0070, +0.0601], insertion −0.0262 [−0.0580, +0.0033].

Both unfavourable comparisons for Grad-CAM++ and positive IG include zero. The mean disadvantage is reproducible but uncertain. Grad-CAM++ was more favourable than its matched random mean on 16 of 30 pairs for each metric. Ranking cells by the signed mean of the same IG pixels instead gave deletion 0.4337 and insertion 0.6925. The reversal supports sensitivity to discarding negative evidence before pooling. This post hoc variant does not replace the original method or establish superiority on new data.

Under neutral replacement, Grad-CAM++ and positive IG insertion both exceeded the single random control on average. Positive IG deletion remained less favourable. The direction of several comparisons therefore depends on the replacement rule. These secondary means are descriptive and have fewer random draws than the primary sensitivity check.

A secondary analysis replaced cells by model-space zero (mid-grey) on all 30 pairs. The original study included only three such pairs. The audit held rankings fixed and used the original single random order for this secondary check. Mean deletion / insertion AUC values were Grad-CAM 0.4172 / 0.5581, Grad-CAM++ 0.4598 / 0.5508, Integrated Gradients 0.4832 / 0.5172, Random 0.4623 / 0.4374, signed 0.3897 / 0.4587.

Six cases were selected for integration stress testing, comprising the three largest original absolute deltas and the first three protocol targets. We used a batch of four steps, verified the 16-step maps against the original batch-one maps, and summed signed pixels in double precision. Captum deltas agreed with the independently computed residuals within 0.00002 logit units. For the zero baseline, median / maximum absolute errors were as follows.
16 steps   /   0.20981 median   /   0.89570 maximum   /   1.0000 median signed correlation with 16 steps.
32 steps   /   0.02006 median   /   0.22253 maximum   /   0.9982 median signed correlation with 16 steps.
64 steps   /   0.00658 median   /   0.01529 maximum   /   0.9987 median signed correlation with 16 steps.
128 steps   /   0.00450 median   /   0.02723 maximum   /   0.9988 median signed correlation with 16 steps.
256 steps   /   0.00352 median   /   0.00805 maximum   /   0.9988 median signed correlation with 16 steps.

At 256 steps, replacing zero with the blurred reference gave median signed correlation 0.623, positive-map correlation 0.607 and median overlap of 6 of the ten highest-ranked cells. Small residuals do not imply baseline invariance. The maximum error need not decrease at every step count. These six deliberately selected cases do not estimate cohort-wide convergence.
