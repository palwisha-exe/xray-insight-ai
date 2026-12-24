# Comparative Evaluation of Explainable Artificial Intelligence Techniques for Multi-Label Chest Radiograph Classification Using Pretrained DenseNet-121

Palwisha Mirani · Biomedical Engineering Graduate · Mehran University of Engineering and Technology, Pakistan

Independent computational study. Educational use only. No peer review or clinical validation.

## Abstract

In 162 frontal radiographs, a pretrained classifier reached macro AUROC 0.670 across seven weak labels. On 30 selected image–target pairs, Grad-CAM showed the most favourable mean curve areas under blur, which itself raised scores in 21 of 30 pairs. Grad-CAM++ placed the largest mean share of positive energy inside 15 target box unions. Numerical integration errors affected some Integrated Gradients maps. These criteria answer distinct questions about the model.

## Introduction

XRayInsight AI is Palwisha Mirani’s independent computational project at the intersection of biomedical engineering and interpretability. How do Grad-CAM, Grad-CAM++ and Integrated Gradients differ in faithfulness, perturbation stability, box agreement and computational cost when explaining one pretrained classifier? The project links an interactive viewer with a fixed evaluation and a second calculation of key statistics. No training, institutional endorsement or peer review is claimed.

## Problem statement

A classification score summarises a whole image. Many different regions can support that score, and coarse spatial agreement need not predict how a score responds to removal. We evaluate those properties separately.

## Research motivation

Interpreting an attractive overlay requires checks against changes in the model, the input and the scoring procedure.

## Research objectives

Compare three attribution rules at fixed weights, measure their costs and quantify disagreement among evaluation criteria.

## Research questions

Which ranking changes the target score most rapidly? How stable are maps to mild changes? Do high attribution regions fall within available boxes?

## Related work

Huang et al. introduced dense feature reuse. Selvaraju et al. and Chattopadhay et al. proposed activation-based localisation methods. Sundararajan et al. integrated gradients along an input path. Randomisation checks and region perturbation studies motivate testing both model dependence and changes in output scores.

![Figure 1. Study design. XAI sampling is separate, with one image per patient per cohort.](../results/figures/figure-01.png)

Figure 1. Study design. XAI sampling is separate, with one image per patient per cohort.

## Dataset description

The shard contains 2,560 records and 162 patient keys. Classification used 162 images, 109 PA and 53 AP. Repeated visits accounted for the remaining 2,398 records. The XAI cohort contains 30 of those patients, including 11 alternate visits. Across both analyses 173 distinct radiographs were processed. Fifteen pairs have target-specific box unions. The XAI selection deliberately enriches boxed cases. Neither the 30 pairs nor perturbation repeats constitute an independent validation cohort.

Only Atelectasis, Consolidation, Pneumothorax, Edema, Effusion, Pneumonia and Cardiomegaly have exact shared names. Infiltration, Mass, Nodule, Emphysema, Fibrosis, Pleural Thickening and Hernia have no supported matching output. No composite labels were inferred. The derivative supplies text-mined positive tags without explicit uncertainty. There were zero explicit missing or uncertain values for the seven constructed binary endpoints. Tag absence is weak evidence only. No individual annotation is used to select a visually pleasing example.

Access alternatives reviewed include credentialed [VinDr-CXR](https://physionet.org/content/vindr-cxr/1.0.0/), [CheXpert](https://stanfordaimi.azurewebsites.net/) which overlaps training, and the [RSNA challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge) with a narrower endpoint. No gated data or challenge terms were accessed on the user's behalf.

Data provided by the [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC). See Wang et al. (CVPR 2017) in the references. The open [timm derivative](https://huggingface.co/datasets/timm/nih-chest-xray-14/tree/c1bf579641b3256b4d49924436984b82bee5834d) re-encodes source PNGs as quality-95 grayscale JPEG. Only test-00000-of-00010.parquet was used. Source metadata and boxes remain in the private local shard. The public manifest supplies the retrieval digest and aggregate counts. Case and pair numbers are separate arbitrary ordinals. No patient key, raw tag list or original study image is exported.

The card requests NIH acknowledgment, the original link and paper citation. Check the terms before reuse. CheXpert training data come from Stanford. The documented training and evaluation sources differ. Identity-level independence cannot be verified across institutions. The shard is a convenience sample and is not representative of the full test partition.

The demonstration and its derived figures use Mikael Häggström’s [PA chest radiograph](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_%28PA%29_chest_radiograph_%28X-ray%29.jpg), released under CC0. It is excluded from the study.

## Source reconciliation

The classification and explanation cohorts share 19 exact radiographs. Eleven additional visits to patients already represented in classification give 162 + 30 − 19 = 173 images. Each of the 15 boxed targets is evaluated three times, giving 45 measurements with 15 distinct patient keys. All 30 explanation patient keys occur in classification. Never pool these as independent samples.

The official [model list](https://mlmed.org/torchxrayvision/models.html) identifies the CheXpert variant as Stanford-trained. Separate provider names support source separation only. We lack a linked training roster and cannot exclude cross-institutional duplication, pretraining exposure or prior model selection on NIH data.

## Model architecture

TorchXRayVision 1.5.7 supplies the CheXpert-only DenseNet-121 architecture and checkpoint catalogue. The independently downloaded official v1 checkpoint is **densenet121-res224-chex**. This study uses pretrained weights without retraining. The NIH and pooled checkpoints were excluded because they include NIH training data.

A one-channel 224 × 224 image passes through a 7 × 7 stem, pooling, dense blocks of 6, 12, 24 and 16 bottleneck layers, three compression transitions, normalisation and ReLU. A 1024 × 7 × 7 activation tensor precedes global averaging and an 18-output linear head. There are 6,966,034 parameters. Only 11 named indices are exposed. Blank metadata entries are never interpreted.

Supported outputs include Atelectasis, Consolidation, Pneumothorax, Edema, Effusion, Pneumonia, Cardiomegaly, Lung Lesion, Fracture, Lung Opacity and Enlarged Cardiomediastinum. Effusion is the source name for pleural effusion. Thresholds for the first seven come from model metadata and have no established clinical validity here. The cross-dataset shift and imperfect report labels limit interpretation.

[Official checkpoint](https://github.com/mlmed/torchxrayvision/releases/download/v1/chex-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt)

SHA-256 1a914ae802170187a4852e594708206c12468eeeefd66aa4e8e26141649d61a4

Only the audited digest is accepted. A restricted class reader handles legacy PyTorch module references before strict state transfer into a fresh network. The digest records this download and is not a publisher signature. See the third-party notices for terms.

![Figure 2. DenseNet-121. Three transition layers separate the four blocks.](../results/figures/figure-02.png)

Figure 2. DenseNet-121. Three transition layers separate the four blocks.

## Mathematical foundations

A convolution sums learned kernel weights times local input values across channels. Dense layer l receives the channel concatenation of all preceding block features. Transitions compress channels and reduce resolution. If A is the final post-ReLU tensor, the class logit is z = b + Σk wk mean(Ak). Each named finding has its own score 1/(1+exp(−z)). The model is constructed without operating-point normalisation or automatic sigmoid. Gradients target z directly.

Grad-CAM averages g = ∂z/∂A spatially by channel, weights A by those averages and takes the positive part. Here g is spatially constant per channel, wk/49. Grad-CAM++ uses the practical gradient-power approximation with α = g²/(2g² + g³ Σij Aij + 10⁻⁶), set to zero for zero gradients. Sum α max(g,0) spatially and combine activations before ReLU. The stabiliser can dominate small derivatives. This first-derivative implementation is distinct from taking literal higher derivatives of a linear logit.

IG for input x relative to b is (x−b) times the integral from 0 to 1 of the input gradient along b+t(x−b). Captum uses Gauss–Legendre quadrature. Residual = sum(IG) − [z(x)−z(b)]. Large residuals warn of inadequate numerical integration. The input is single channel.

Deletion and insertion integrate sigmoid score against fraction changed, summing interval width times the average endpoint score. Lower deletion and higher insertion favour earlier positive evidence under that replacement. Pearson r measures centred linear agreement. IoU divides intersection by union. SSIM uses 7 × 7 windows, unit data range and sample covariance after independent peak scaling. Positive energy is attribution sum inside the box union divided by total positive mass. A pointing hit places the first row-major maximum inside that union.

AUROC equals the probability that a randomly selected positive outranks a negative with half credit for ties. AP sums precision times recall increments. Sensitivity = TP/(TP+FN), specificity = TN/(TN+FP), precision = TP/(TP+FP), F1 = 2TP/(2TP+FP+FN). Undefined quantities remain missing. Macro averages weight eligible labels equally.

## Explainability techniques

**Grad-CAM** highlights positive combinations of final feature channels. Its coarse 7 × 7 support cannot delineate a lesion.

**Grad-CAM++** changes the weighting of positive gradients. It may retain similar spatial patterns across different targets or after classifier changes.

**Integrated Gradients** assigns signed contributions to individual pixels relative to mid-grey, the midpoint of the documented intensity range. Zero in model space is not black. Positive and negative contributions can cancel. Review the residual and compare baselines.

Each method explains the same raw logit without persistent hooks or accumulated parameter gradients. Bilinear interpolation uses half-pixel centres. The comparison ranks cell means of positive evidence before any colour normalisation. CAM upsampling smooths the response while cell averaging reduces IG resolution. Brightness is relative to each map and never measures disease severity.

![Figure 8. CC0 demo. Independent positive scales. Overlays fade with evidence strength.](../results/figures/figure-08.png)

Figure 8. CC0 demo. Independent positive scales. Overlays fade with evidence strength.

## Experimental design

## Fixed pilot protocol

Use the first timm NIH test shard only. Randomly permute rows with PCG64 seed 412. Require AP/PA, complete patient key, label list, readable nonconstant 1024² grayscale and unique decoded pixels. Keep one image per patient. First 200 eligible patients form the classification sample. Use all seven exact shared labels. Treat absent tags as weak negatives. Use source checkpoint operating points on sigmoid scores as exploratory fixed cutoffs. No calibration, threshold optimisation or model fitting.

From the same shard first select up to 15 distinct patients with compatible boxes, using the first compatible boxed label in source order. Fill to 30 with distinct patients from classification in sampling order, cycling through shared classes. No score-based exclusions. Classification and XAI cohorts can intersect. First pair measures cost and is retained. First three pairs receive secondary baseline and sanity controls.

Explain one raw logit per pair. Rank positive evidence averaged over 7 × 7 equal cells on the model grid. Use stable ties and a seeded random ordering. Replace by Gaussian blur (SD 12 input pixels), then separately by neutral grey on three pairs. Evaluate sigmoid score after 0, 7, …, 49 cells and integrate by trapezoids. Use 16-step Gauss–Legendre IG from zero, batch one. Check blurred IG reference on three cases. Perturb each input with Gaussian SD 10.24 model units, brightness +20.48 and contrast ×1.02 separately, clipping to ±1024. Flag absolute score shifts above 0.05. Compare positive maps by Pearson correlation, top 10 of 49 cells IoU and unit-peak SSIM. Exclude degenerate rankings and record missing values. Compute box union coverage, peak hit, energy share and top 20% pixel IoU on pixel centres. Bootstrap whole pairs or patients with replacement 1000 times, seed 412. Use descriptive paired mean differences without significance tests.

Pre-inference feasibility amendment. The shard has only 162 unique patient keys among 2,560 images. Use all eligible patients up to the 200 cap. A boxed XAI image may be a different visit to that used in classification. Retain one per patient within each analysis and never pool the cohorts for inference.

## Evaluation metrics


The evaluation uses frontal grayscale images with a known 8-bit range. TorchXRayVision scales stored intensity x to 1024(2x/max−1), crops a centred square and uses its scikit-image resizer with constant padding to reach 1 × 224 × 224. No per-image contrast stretch is applied. Local RGB inputs first use OpenCV luma conversion. Reprojection resizes only to the saved square and marks excluded margins as missing. Pixel-centre coordinates map back using the crop offset plus (index + 0.5) times side/224 minus 0.5. Charts subsample the full projected field for display only.

The optional DICOM adapter accepts uncompressed little-endian Part 10 monochrome single frames, 8 or 16 allocated bits, linear rescale and no padding, modality LUT or inverse presentation LUT. It maps signed values through theoretical stored endpoints after slope/intercept and reverses MONOCHROME1. This is an engineering adaptation, not a validated equivalent to CheXpert preprocessing. Window percentages affect preview only. The source array remains intact. No automatic orientation correction or modality verification is attempted.
Lower deletion and higher insertion integrals indicate faster removal and recovery under the specified replacement rule. Average precision weights precision by recall increments.

## Results

The seven shared labels had macro AUROC 0.670 and macro average precision 0.205 across 162 patients. Edema AUROC was 0.984 with only two positives. This estimate is too fragile for claims of reliable detection. Pneumonia AUROC was 0.486 with four positives. Nineteen of the 30 selected explanation targets agreed with weak tags at the transferred threshold and 11 disagreed.

Atelectasis   /   23 tagged   /   AUROC 0.603   /   AP 0.178
Cardiomegaly   /   10 tagged   /   AUROC 0.760   /   AP 0.302
Consolidation   /   6 tagged   /   AUROC 0.524   /   AP 0.055
Edema   /   2 tagged   /   AUROC 0.984   /   AP 0.367
Effusion   /   16 tagged   /   AUROC 0.705   /   AP 0.237
Pneumonia   /   4 tagged   /   AUROC 0.486   /   AP 0.029
Pneumothorax   /   14 tagged   /   AUROC 0.628   /   AP 0.267

![Figure 13. ROC by weak label. Edema has only two positives.](../results/figures/figure-13.png)

Figure 13. ROC by weak label. Edema has only two positives.

![Figure 14. PR by weak label. Edema has only two positives.](../results/figures/figure-14.png)

Figure 14. PR by weak label. Edema has only two positives.

## Statistical analysis

The analysis unit is one patient in each cohort. ROC and precision–recall curves use binary report tags. Labels with fewer than five examples on either side have no bootstrap intervals. For the others use the 2.5th and 97.5th percentiles of valid patient bootstrap replicates. Discard single-class draws and report their remaining count. Macro results are descriptive.

Average the three perturbations within each pair before computing stability summaries. Resample aligned pairs, never separate methods. Effect sizes are raw paired mean differences. The tables include sample SD, median, quartiles, IQR and percentile intervals. Timing totals combine one inference and one explanation, excluding model load, IO and plotting. Peak RSS is a cumulative process high-water mark, not method memory. Timing reflects local machine load and overlapping processes. No hypothesis tests, multiplicity-adjusted significance claims or clinical decision thresholds are made.

## Comparative discussion

Grad-CAM yielded mean deletion AUC 0.485 and insertion AUC 0.623, compared with random ordering at 0.562 and 0.557. Paired differences were −0.077 (descriptive 95% interval −0.119 to −0.040) and +0.065 (0.031 to 0.105). Grad-CAM++ scored 0.579 and 0.528. IG scored 0.588 and 0.530. These comparisons use the original single random order per pair. Blur raised 21 of 30 target scores. The control and score trajectories matter because deleting evidence need not reduce a score monotonically.

![Figure 9. Deletion over 30 matched pairs. Perturbations can change the input distribution.](../results/figures/figure-09.png)

Figure 9. Deletion over 30 matched pairs. Perturbations can change the input distribution.

![Figure 10. Insertion over 30 matched pairs. Perturbations can change the input distribution.](../results/figures/figure-10.png)

Figure 10. Insertion over 30 matched pairs. Perturbations can change the input distribution.

## Stability and localisation

On 15 boxed pairs, Grad-CAM++ had five peak hits, IG three and Grad-CAM two. Mean positive energy shares were 0.168, 0.140 and 0.122 respectively against mean area 0.092. Different criteria favoured different explanations. High mean correlations under mild perturbations (0.998 Grad-CAM, 0.999 Grad-CAM++, 0.935 IG) coexisted with mean correlation 0.697 for Grad-CAM++ after resetting the classifier head on three cases. No absolute score shift exceeded 0.05.

![Figure 11. Mean across three changes per pair. Positive maps only.](../results/figures/figure-11.png)

Figure 11. Mean across three changes per pair. Positive maps only.

![Figure 15. Energy inside box unions for 15 pairs. Area is a uniform-energy comparator.](../results/figures/figure-15.png)

Figure 15. Energy inside box unions for 15 pairs. Area is a uniform-energy comparator.

## Computational cost

Mean CPU attribution times were 0.036 s, 0.045 s and 1.365 s respectively in method order Grad-CAM, Grad-CAM++ and IG. In a separate one-image probe MPS was slower, with maximum absolute score discrepancy below 0.000001. CPU was used throughout the benchmark.

![Figure 12. CPU seconds after warm-up, excluding loading.](../results/figures/figure-12.png)

Figure 12. CPU seconds after warm-up, excluding loading.

## Failure cases

All 90 primary positive maps had nonzero range. Median absolute IG completeness residual was 0.083 logit units. In a post hoc rerun of the three largest absolute residuals, 64 steps reduced them from 0.896, 0.289 and 0.241 to 0.004, 0.015 and 0.009. The primary comparison retains the original values and should be repeated with a predefined tolerance. Blur-reference IG maps had mean positive correlation 0.666 with zero-reference IG over three pairs.

A constant zero input exactly matches the IG baseline and yielded three degenerate IG maps. One Grad-CAM constant-input map was also degenerate. Other CAMs retained structure without image content. Grad-CAM++ and IG also had mean cross-target correlations of 0.693 and 0.772 on the small control subset. Model sensitivity warrants further investigation.

## Post hoc sensitivity analysis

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

![Figure 17. Post hoc checks. Zero-reference IG and paired 95% bootstrap intervals against ten random orders per pair. Negative favours deletion, positive favours insertion.](../results/figures/figure-17.png)

Figure 17. Post hoc checks. Zero-reference IG and paired 95% bootstrap intervals against ten random orders per pair. Negative favours deletion, positive favours insertion.

## Limitations

The single NIH shard, noisy label mapping and low positive counts limit inference. CheXpert score thresholds may transfer poorly. Neither AUROC nor high visual overlap demonstrates calibrated probability or clinical value. Blur and neutral replacements can create unrealistic inputs. The original random comparison used one permutation per pair. The audit adds ten per pair. Positive-only ranking omits negative evidence. Ties, spatial resolution and baseline choice can affect outcomes. Boxes loosely enclose findings and may omit secondary regions. The head-reset check covers three pairs and only one layer. Larger samples, independent expert annotations, additional replacement mechanisms and convergence criteria set before analysis would strengthen future work.

## Ethical considerations

Independent research and teaching only. No diagnosis, triage, clinical reporting or treatment recommendations. Model scores may reflect acquisition devices, borders and cohort bias. Never upload private radiographs to a hosted service. File metadata is excluded from reports, but visible text may identify a person. Local analysis cannot guarantee anonymisation. Input pixels remain in session memory. Session PDF and image exports include pixels. Clear the session and protect downloads. No inference API receives images.

## Conclusion

The blur control strongly changes target scores. The measured ordering warrants replication with other replacement operators. Box energy and stability alone cannot establish a faithful explanation or identify disease.

## Future work

Prespecify a convergence tolerance, increase independent patient coverage, expand randomisation controls and compare replacement rules on an independently annotated cohort.

## References

1. Huang G, Liu Z, van der Maaten L, Weinberger KQ (2017). [Densely Connected Convolutional Networks](https://ieeexplore.ieee.org/abstract/document/8099726). CVPR.
2. Cohen JP et al. (2022). [TorchXRayVision: A library of chest X-ray datasets and models](https://proceedings.mlr.press/v172/cohen22a). MIDL. [Model documentation](https://mlmed.org/torchxrayvision/models.html) and [source](https://github.com/mlmed/torchxrayvision/blob/main/torchxrayvision/models.py).
3. Selvaraju RR et al. (2017). [Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization](https://arxiv.org/abs/1610.02391). ICCV.
4. Chattopadhay A et al. (2018). [Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks](https://ieeexplore.ieee.org/abstract/document/8354201/authors). WACV.
5. Sundararajan M, Taly A, Yan Q (2017). [Axiomatic Attribution for Deep Networks](https://proceedings.mlr.press/v70/sundararajan17a). ICML.
6. Adebayo J et al. (2018). [Sanity Checks for Saliency Maps](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html). NeurIPS.
7. Petsiuk V, Das A, Saenko K (2018). [RISE: Randomized Input Sampling for Explanation of Black-box Models](https://cse.iitkgp.ac.in/~adas/papers/BMVC_2018_RISE.pdf). BMVC.
8. Wang X et al. (2017). [ChestX-ray8: Hospital-Scale Chest X-Ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases](https://arxiv.org/abs/1705.02315). CVPR. Data provided by the [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC). [Derivative dataset card](https://huggingface.co/datasets/timm/nih-chest-xray-14).
9. Irvin J et al. (2019). [CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison](https://cdn.aaai.org/ojs/3834/3834-13-6892-1-10-20190701.pdf). AAAI.
