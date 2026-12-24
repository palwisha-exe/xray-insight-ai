Data provided by the [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC). See Wang et al. (CVPR 2017) in the references. The open [timm derivative](https://huggingface.co/datasets/timm/nih-chest-xray-14/tree/c1bf579641b3256b4d49924436984b82bee5834d) re-encodes source PNGs as quality-95 grayscale JPEG. Only test-00000-of-00010.parquet was used. Source metadata and boxes remain in the private local shard. The public manifest supplies the retrieval digest and aggregate counts. Case and pair numbers are separate arbitrary ordinals. No patient key, raw tag list or original study image is exported.

The card requests NIH acknowledgment, the original link and paper citation. Check the terms before reuse. CheXpert training data come from Stanford. The documented training and evaluation sources differ. Identity-level independence cannot be verified across institutions. The shard is a convenience sample and is not representative of the full test partition.

The demonstration and its derived figures use Mikael Häggström’s [PA chest radiograph](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_%28PA%29_chest_radiograph_%28X-ray%29.jpg), released under CC0. It is excluded from the study.

## Source reconciliation

The classification and explanation cohorts share 19 exact radiographs. Eleven additional visits to patients already represented in classification give 162 + 30 − 19 = 173 images. Each of the 15 boxed targets is evaluated three times, giving 45 measurements with 15 distinct patient keys. All 30 explanation patient keys occur in classification. Never pool these as independent samples.

The official [model list](https://mlmed.org/torchxrayvision/models.html) identifies the CheXpert variant as Stanford-trained. Separate provider names support source separation only. We lack a linked training roster and cannot exclude cross-institutional duplication, pretraining exposure or prior model selection on NIH data.
