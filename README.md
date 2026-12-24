# XRayInsight AI

[Open the live interactive application](https://xray-insight-ai.streamlit.app/) · Public sample only. File uploads are disabled on Community Cloud.

**How well do three attribution methods explain the same chest radiograph classifier?**

Palwisha Mirani · Biomedical Engineering Graduate · Mehran University of Engineering and Technology, Pakistan

Independent, AI-assisted computational study. Educational use only. The application cannot establish diagnoses, disease location or suitability for patient care.

![Interactive dashboard](assets/overview.png)

## From input to evidence

Explore a public sample across ten Streamlit views. Inspect the crop, run a frozen TorchXRayVision CheXpert DenseNet-121, select one class logit and compare Grad-CAM, Grad-CAM++ and Captum Integrated Gradients. Review stability, localisation and perturbation curves separately. Export CSV, JSON, PNG, PDF and a study archive. [User guide](docs/user_guide.md) · [Architecture and outputs](docs/model_card.md)

![Attribution comparison](assets/comparison.png)

The 18-output head has 11 named findings. Atelectasis, consolidation, pneumothorax, edema, effusion, pneumonia and cardiomegaly enter the NIH evaluation. Lung lesion, fracture, lung opacity and enlarged cardiomediastinum are available for exploration only.

## Run locally

Use Python 3.11 and a new environment. The first inference downloads the official model and verifies its digest. Review [terms and attribution](THIRD_PARTY_NOTICES.md) first. No dataset download is needed to explore the app.

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
~~~

For local uploads use ./run.sh on macOS with de-identified, permitted images only. Never upload private scans or export embedded identifiers. See [reproduction instructions](docs/reproducibility.md) and [hosting notes](docs/deployment.md).

## Results

On 162 distinct patients from one NIH test shard, macro AUROC was 0.670 and macro average precision 0.205. Labels are weak and some classes have very few positives. On 30 separately selected patient–target pairs, lower deletion and higher insertion mean AUC indicate faster change under the specified blur protocol.

| Ranking | Deletion | Insertion | Mean CPU seconds per map |
|---|---:|---:|---:|
| Grad-CAM |0.485|0.623|0.036|
| Grad-CAM++ |0.579|0.528|0.045|
| Integrated Gradients |0.588|0.530|1.365|
| Random |0.562|0.557|—|

![Mean deletion profiles](results/figures/figure-09.png)

Grad-CAM++ had the largest mean positive energy inside target boxes on 15 pairs, but some controls retained similar maps after head randomisation. Integration residuals also warrant caution. Read the [report](results/reports/research.pdf), [protocol](docs/experimental_protocol.md), [failure analysis](docs/failures.md), [limitations](docs/limitations.md) and [references](docs/references.md).

## Repository guide

- app.py and .streamlit provide navigation and presentation.
- src contains PyTorch inference, imaging, NumPy/SciPy metrics, Plotly views and ReportLab exports.
- experiments contains data preparation, analysis, figure generation and independent checks.
- results contains tables, figures, manifests and the report. assets holds the CC0 demonstration and screenshots.
- docs and tests contain methods, provenance, technical controls and validation.

[Rights](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Audit](docs/audit.md)

## Critical re-evaluation

The table above preserves the original single random order per pair. Ten further orders per pair produced mean AUCs of 0.5622 for deletion and 0.5558 for insertion. Both Grad-CAM++ and positive-only IG had less favourable mean results than these controls, with paired intervals spanning zero. A post hoc signed IG comparison reversed the ordering. Blur increased 21 of 30 endpoint scores. The scores measure responses to a specified intervention and cannot validate clinical explanations.

See the [sensitivity analysis](docs/sensitivity.md), [classification recheck](results/tables/verified.csv) and [audit](docs/audit.md). The publication package intentionally omits case-level records, the private pair-indexed Figure 16 and weights. Figure numbers follow the full study.
