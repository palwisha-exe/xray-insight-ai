TorchXRayVision 1.5.7 supplies the CheXpert-only DenseNet-121 architecture and checkpoint catalogue. The independently downloaded official v1 checkpoint is **densenet121-res224-chex**. This study uses pretrained weights without retraining. The NIH and pooled checkpoints were excluded because they include NIH training data.

A one-channel 224 × 224 image passes through a 7 × 7 stem, pooling, dense blocks of 6, 12, 24 and 16 bottleneck layers, three compression transitions, normalisation and ReLU. A 1024 × 7 × 7 activation tensor precedes global averaging and an 18-output linear head. There are 6,966,034 parameters. Only 11 named indices are exposed. Blank metadata entries are never interpreted.

Supported outputs include Atelectasis, Consolidation, Pneumothorax, Edema, Effusion, Pneumonia, Cardiomegaly, Lung Lesion, Fracture, Lung Opacity and Enlarged Cardiomediastinum. Effusion is the source name for pleural effusion. Thresholds for the first seven come from model metadata and have no established clinical validity here. The cross-dataset shift and imperfect report labels limit interpretation.

[Official checkpoint](https://github.com/mlmed/torchxrayvision/releases/download/v1/chex-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt)

SHA-256 1a914ae802170187a4852e594708206c12468eeeefd66aa4e8e26141649d61a4

Only the audited digest is accepted. A restricted class reader handles legacy PyTorch module references before strict state transfer into a fresh network. The digest records this download and is not a publisher signature. See the third-party notices for terms.
