# Credits and redistribution

- The demonstration image in assets/sample.jpeg, screenshots and figures is Mikael Häggström’s [PA radiograph](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_%28PA%29_chest_radiograph_%28X-ray%29.jpg), CC0. Derived overlays were generated locally.
- Data provided by the NIH Clinical Center. See [source, derivative and access conditions](docs/data_provenance.md). The archive excludes study images, patient keys and box annotations. Review the derivative and original terms before sharing derived record-level scores.
- Cohen et al., [TorchXRayVision](https://github.com/mlmed/torchxrayvision), provides the architecture and CheXpert checkpoint catalogue. Model weights are fetched separately. Code licensing does not establish hosted model rights. Review source terms before redistribution or public serving.
- Embedded font notices accompany the [DejaVu](docs/LICENSE_DEJAVU) and [Bitstream Vera](docs/bitstream-vera-license.txt) fonts.
- Python dependencies are installed separately under their respective licences. See [pinned dependencies](requirements-lock.txt) and [research credits](docs/references.md).

## Release review

The [upstream licence](https://github.com/mlmed/torchxrayvision/blob/main/LICENSE) distinguishes Apache 2.0 library code from [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) main-library weights. Credit Joseph Paul Cohen and the TorchXRayVision contributors, [Cohen et al., MIDL 2022](https://proceedings.mlr.press/v172/cohen22a). The installed 1.5.7 notice omits the explicit weight line. The application retrieves the [original CheXpert checkpoint](https://github.com/mlmed/torchxrayvision/releases/download/v1/chex-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt) separately. It transfers unchanged parameters, bypasses operating-point score normalisation and generates new visualisations. No Stanford training data, model files or baseline-model packages are bundled.

Data provided by the [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC). Wang et al., ChestX-ray8, CVPR 2017, cited in [References](docs/references.md). [NIH image access and attribution guidance](https://cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest) permits image use with attribution. The [timm derivative](https://huggingface.co/datasets/timm/nih-chest-xray-14) cites those conditions. This release reports aggregate statistics and original plots. The conservative exclusion of individual files and annotations is a privacy and provenance decision. No blanket right to repackage other datasets is asserted.

The public demonstration was cropped, resized and overlaid for the figures. All dependencies are installed separately. Embedded typeface notices apply to rendered materials. No institutional endorsement is implied.
