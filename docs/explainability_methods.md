**Grad-CAM** highlights positive combinations of final feature channels. Its coarse 7 × 7 support cannot delineate a lesion.

**Grad-CAM++** changes the weighting of positive gradients. It may retain similar spatial patterns across different targets or after classifier changes.

**Integrated Gradients** assigns signed contributions to individual pixels relative to mid-grey, the midpoint of the documented intensity range. Zero in model space is not black. Positive and negative contributions can cancel. Review the residual and compare baselines.

Each method explains the same raw logit without persistent hooks or accumulated parameter gradients. Bilinear interpolation uses half-pixel centres. The comparison ranks cell means of positive evidence before any colour normalisation. CAM upsampling smooths the response while cell averaging reduces IG resolution. Brightness is relative to each map and never measures disease severity.
