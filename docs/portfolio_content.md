# XRayInsight AI
## Comparative evaluation of explanations for pretrained chest radiograph classification

Three attribution methods, one frozen DenseNet-121 and a controlled study of model behaviour.

## Overview

XRayInsight AI explores how three explanation methods represent evidence used by a pretrained chest radiograph classifier. The interactive application connects class scores with visual attribution, perturbation experiments and numerical checks. A separate pilot evaluates classification on 162 radiographs and compares explanations across 30 selected image–target pairs using complementary quantitative criteria.

## Detailed description

I developed XRayInsight AI with AI-assisted programming to investigate how different explanations of a single classifier behave under controlled changes. I integrated a pretrained CheXpert DenseNet-121 through TorchXRayVision and used a separate NIH data source for evaluation. The application lets users inspect preprocessing, select a finding and compare Grad-CAM, Grad-CAM++ and Integrated Gradients on the same image.

The classification pilot covered seven shared findings across 162 patients. I examined explanation quality separately on 30 image–target pairs by measuring changes in model scores during region removal and restoration. I also compared maps after small image changes and measured attribution inside available target boxes. Grad-CAM produced the strongest mean removal and restoration results under the chosen blur protocol, while Grad-CAM++ placed the largest mean share of positive energy inside boxes. Numerical convergence checks revealed sensitivity to the number of integration steps. Blur itself increased 21 of 30 scores. This limits the interpretation of these curves as evidence of model faithfulness.

## Research problem and objectives

A whole-image score does not specify which regions influenced it. Test perturbation response, repeatability, spatial agreement and computational cost separately.

## Methods, data and outcomes

The frozen four-block DenseNet takes a single 224 × 224 channel. Grad-CAM and Grad-CAM++ use final convolutional features. Integrated Gradients follows a path from a zero reference. One NIH test shard yielded 1,134 weak-label comparisons, macro AUROC 0.670 and macro AP 0.205. Mean deletion and insertion AUC were 0.485 and 0.623 for Grad-CAM, versus 0.562 and 0.557 for random ordering.

## Contribution, challenges and limits

My contribution combines implementation, matched evaluation and interpretation of existing methods. Inverse crop mapping preserves alignment. A post hoc 64-step check reduced three large integration residuals. Weak tags, sparse boxes and selected cases limit interpretation. Future work should test additional cohorts, reference images and prespecified convergence rules.

## Stack and skills

Python, PyTorch, TorchXRayVision, Captum, NumPy, OpenCV, Plotly and Streamlit. Skills include biomedical image processing, experimental design, statistical analysis, reproducible scripting and uncertainty communication.

## Europass

Independent biomedical computing project evaluating pretrained classification and visual attribution on frontal chest radiographs.

- Integrated a frozen DenseNet-121 with an interactive Python dashboard.
- Evaluated seven weak labels across 162 patients and documented sampling constraints.
- Compared 90 primary attribution maps with perturbation, runtime and stability controls.

## LinkedIn

I investigated how three explanations of the same classifier respond to image changes. The method with the strongest perturbation scores differed from the one with the most energy inside boxes. This educational pilot helped me examine the limits of each evaluation criterion.

## GitHub

Interactive chest radiograph attribution viewer and reproducible comparison of Grad-CAM, Grad-CAM++ and Integrated Gradients using pretrained DenseNet-121.

## Scholarship relevance

This project demonstrates preparation for graduate research in medical imaging through careful handling of weak labels, reproducible comparisons and explicit discussion of negative results.

## Image captions

- Public demonstration radiograph with three independently scaled attribution overlays.
- Target score during ranked region removal across 30 matched pairs.
- Integration residuals before and after a post hoc step-count check.

## Interpretation after independent checks

Ten additional random rankings per target showed uncertainty in the unfavourable comparisons for Grad-CAM++ and positive-only Integrated Gradients. Keeping signed IG before spatial pooling changed the ordering. These exploratory findings illustrate the importance of explicitly reporting the reference image, sign convention and region aggregation. No clinical effectiveness is claimed.
