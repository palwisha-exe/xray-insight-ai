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
