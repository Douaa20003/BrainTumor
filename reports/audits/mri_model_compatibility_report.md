# MRI Model Compatibility Audit

## Executive summary

The repository contains five folds each of experimental MRI 2D and MRI 3D classifiers, plus two downstream scikit-learn fusion estimators. The classifier checkpoints are weight mappings only; neither family has a complete, executable inference contract in the repository.

- **MRI 2D:** the tensor-key topology is strongly ResNet-18-compatible, but the exact constructor, preprocessing, slice-selection policy, complete class map, and output interpretation are not established. **Status: architecture reconstruction required.**
- **MRI 3D:** the weights show a two-channel 3D convolutional classifier, but the exact architecture and inference contract cannot be reconstructed reliably from the available source and configuration. **Status: not recoverable with available information.**
- **Segmentation:** the source includes 2D and 3D U-Net implementations and configs, but no trained segmentation checkpoint was found. **Status: no segmentation model can be activated.**
- **Fusion estimators:** both serialized estimators can be inspected as feature-fusion pipelines, not standalone MRI classifiers. They require additional clinical/omics inputs and a compatible CNN output; their semantic output mappings are incomplete.

No prediction, checkpoint tensor loading, model execution, or clinical validation was performed. Existing metrics files are treated as historical artifacts, not reproduced evidence of performance. No patient-level CSV rows are reproduced in this report.

## Scope and method

The audit covered MRI weights and related artifacts under `models/checkpoints/`, `models/exported/`, plus the project model, preprocessing, training, configuration, and MRI testing code. Checkpoint metadata was inspected without executing model code or loading tensor storage. SHA-256 hashes were calculated for the checkpoint files. The project-local fusion `.joblib` artifacts were deserialized in the existing `.venv_tcga` environment to inspect estimator and pipeline structure; no `predict` call was made.

The distinction between **observed** and **unknown** is intentional: tensor shapes can constrain an architecture, but do not prove its forward pass, preprocessing, training provenance, or class semantics.

## 1. MRI checkpoint inventory

Each exported checkpoint is byte-identical to the same-named checkpoint under `models/checkpoints/`. SHA-256 is included for the unique artifact; its exported copy has the same hash.

| Family / fold | Checkpoint path | Size (bytes) | SHA-256 | Identical exported copy |
|---|---|---:|---|---|
| 2D / 0 | `models/checkpoints/irm_2d/grade_cnn2d_fold0.pt` | 44,788,619 | `E716550838564B9DD9C7686905D046D3717673B1D6E14C7CD322C1E089644258` | `models/exported/mri_2d/grade_cnn2d_fold0.pt` |
| 2D / 1 | `models/checkpoints/irm_2d/grade_cnn2d_fold1.pt` | 44,788,619 | `CA638D4D38787EA340A2494C7852957FF1C761A63CE84383CBA1CD8B03289FAD` | `models/exported/mri_2d/grade_cnn2d_fold1.pt` |
| 2D / 2 | `models/checkpoints/irm_2d/grade_cnn2d_fold2.pt` | 44,788,619 | `F7777C679EF412C29FA0E8AB0A754370AADD3A220D7ED46240880FC0F804A7BC` | `models/exported/mri_2d/grade_cnn2d_fold2.pt` |
| 2D / 3 | `models/checkpoints/irm_2d/grade_cnn2d_fold3.pt` | 44,788,619 | `7F9DF7BFD817C84992E61CED2B93B1966C9647D81365B3AFCCE2062246F81B3D` | `models/exported/mri_2d/grade_cnn2d_fold3.pt` |
| 2D / 4 | `models/checkpoints/irm_2d/grade_cnn2d_fold4.pt` | 44,788,619 | `7E1DB5D45F75291ECD26C65CBB4EA0D2F867E7D17C7EBF972D64891D1561E72C` | `models/exported/mri_2d/grade_cnn2d_fold4.pt` |
| 3D / 0 | `models/checkpoints/irm_3d/idh_cnn_fold0.pt` | 1,210,971 | `0CD4F2540D9AD1822CEC4A2E0158099255FAE5DBCC26D902058C996BF77DD78A` | `models/exported/irm/idh_cnn_fold0.pt` |
| 3D / 1 | `models/checkpoints/irm_3d/idh_cnn_fold1.pt` | 1,210,971 | `884C9B8438A0194CA126FA156618EC1A98F67655948CF69A839D6A3FD5705E59` | `models/exported/irm/idh_cnn_fold1.pt` |
| 3D / 2 | `models/checkpoints/irm_3d/idh_cnn_fold2.pt` | 1,210,971 | `A30AD07492D9C109C2716AA832846207C304DC88AD4782E9FF33BBF598BE160A` | `models/exported/irm/idh_cnn_fold2.pt` |
| 3D / 3 | `models/checkpoints/irm_3d/idh_cnn_fold3.pt` | 1,210,971 | `860EAB54D88B2C82AF599C3858E5B10C29B240900513B0AFF3CABE71DF61A30E` | `models/exported/irm/idh_cnn_fold3.pt` |
| 3D / 4 | `models/checkpoints/irm_3d/idh_cnn_fold4.pt` | 1,210,971 | `B8C00A68ED5CDE415B05BFADA84BA9B4FE5EE78EC8397C1840AA6553187E027A` | `models/exported/irm/idh_cnn_fold4.pt` |

The five folds within each family have matching tensor-key, shape, and dtype signatures, but different weight hashes. The `.pt` roots are raw state mappings (`OrderedDict` for 2D, mapping for 3D), not checkpoint dictionaries containing `model_state`. No other trained MRI segmentation checkpoint was identified.

### Related serialized models

| Artifact | Observed structure | MRI inference implications |
|---|---|---|
| `fusion2d_lr.joblib` in `models/checkpoints/irm_2d/` and `models/exported/mri_2d/` | `SimpleImputer` → `StandardScaler` → `LogisticRegression`; 34 ordered features; internal classes `[0, 1]`; logistic regression uses `C=0.3`, L2, `lbfgs`, `max_iter=2000`. | Requires the CNN `logit_cnn` plus age, gender, and omics-cluster features. It is not an image-only model, and the full semantic label mapping is not present. |
| `fusion_lr.joblib` in `models/checkpoints/irm_3d/` and `models/exported/irm/` | `StandardScaler` → `LogisticRegression`; 7 ordered features; internal classes `[0, 1]`; `C=0.1`, balanced class weights, L2, `lbfgs`, `max_iter=2000`. | Requires CNN `logit_cnn`, age, sex, and MGMT one-hot values. It is not a standalone MRI model, and its class semantics are not documented completely. |

The estimator structures above were inspected from the local artifacts; no model outputs were generated.

## 2. Architecture and input/output contracts

### MRI 2D classifier

**Observed in checkpoint metadata**

- 122 tensor entries per fold.
- Key topology matches a standard ResNet-18 layout: `layer1`–`layer4` each contain two residual blocks.
- First convolution: `conv1.weight` shape `(64, 3, 7, 7)`, establishing three input channels.
- Classifier weight: `fc.weight` shape `(1, 512)`, establishing a one-scalar output head.
- `fusion2d_config.json` declares `img_size: 224` and `grade_1_is: G3`.

**What can and cannot be concluded**

- A ResNet-18-compatible reconstruction is a credible hypothesis from names and tensor shapes, not proof of the exact model implementation or its forward pass. The repository does not include the classifier constructor or a strict-load test against a verified source implementation.
- The expected tensor is consistent with `[batch, 3, 224, 224]`, but image-to-channel conversion, intensity range, normalization, augmentation/inference transforms, slice selection, and any fold aggregation rule are missing.
- The head emits one scalar, but the checkpoint does not say whether it is a logit or probability, nor does it include an activation, threshold, or calibration method. The config supplies only a partial grade mapping (`grade_1_is: G3`); the complete class labels and the meaning of the other class are not established.
- The recovered experimental slice protocol uses tumor masks for slice selection. That information is not available for an unannotated new upload, so a production slice-selection policy cannot be assumed equivalent.

**Assessment:** `Architecture reconstruction required`; do not enable inference until the original model/preprocessing/class contract is recovered and validated.

### MRI 3D classifier

**Observed in checkpoint metadata**

- 28 tensor entries per fold.
- First convolution `f.0.0.weight` has shape `(16, 2, 3, 3, 3)`, establishing two input channels and a 3D convolution.
- Other observed channel widths are 16, 32, 64, and 128; `f.6.weight` has shape `(64, 128)` and `h.1.weight` has shape `(1, 64)`.
- `config_irm.json` declares modalities `T1c` and `FLAIR`, and `size: 96`.
- The filename contains `idh_cnn`; this suggests an IDH task but does not establish the learned label map.

**Unknown contract**

- No matching classifier class or forward method exists in the repository. The terse parameter names and tensor dimensions are insufficient to determine layer ordering, pooling, nonlinearities, spatial handling, or output semantics with confidence.
- `size: 96` does not document axis convention, orientation, resampling, voxel spacing, crop/pad policy, or whether the expected spatial input is exactly `96×96×96`.
- The normalization method, two-channel construction, required NIfTI metadata handling, output activation/threshold, class map, calibration, and fold use are not specified.
- A single output head is present, but its meaning is undocumented. The model cannot safely be treated as producing a probability or a known binary class.

**Assessment:** `Not recoverable with available information`. The missing architecture and preprocessing provenance are blockers independent of installing PyTorch.

### Contract completeness by checkpoint family

| Contract item | 2D CNN folds | 3D CNN folds |
|---|---|---|
| Input channels / dimensions | 3 channels; config declares 224 image size. Exact tensor layout beyond the convolution and image-to-channel conversion are not documented. | 2 channels; config declares size 96. Full spatial shape, axis order, orientation, and voxel geometry are not documented. |
| Output dimensions / class count | One scalar per input (`[batch, 1]`). Semantic class count, activation, threshold, and full class map are not recorded; the config only says `grade_1_is: G3`. | One scalar output head. Class count, output interpretation, threshold, and class map are not recorded; `idh` in the filename is suggestive, not a label contract. |
| Training metadata | Fold number is inferable from the filename. Checkpoint-specific framework/version, seed, optimizer, loss, split manifest, selected epoch, and class encoder are absent. | Fold number is inferable from the filename. Checkpoint-specific framework/version, seed, optimizer, loss, split manifest, selected epoch, and class encoder are absent. |
| Input file format | Not specified by checkpoint/config. No authoritative image decoder or grayscale/RGB conversion contract was found. | Config specifies modalities but not an input container or NIfTI orientation/resampling contract. `nibabel` being installed does not establish the expected preprocessing. |
| Normalization / preprocessing | Not specified. The four-channel nonzero z-score helper belongs to the U-Net pipeline and is not a compatible substitute. | Not specified. The four-channel nonzero z-score helper does not match the two-channel classifier input. |

### Segmentation architectures

The code contains separate baseline segmentation architectures:

- `UNet2D`: configured for 4 input channels, 3 output channels, base width 16, and 256×256 patches.
- `UNet3D`: configured for 4 input channels, 3 output channels, base width 8, and 96×96×96 patches.
- `configs/data.yaml` declares T1/T1ce/T2/FLAIR modalities and WT/TC/ET regions. `preprocess_modalities()` applies per-channel nonzero z-score normalization to exactly four channels.

These are not the 2-channel/3-channel scalar-output MRI classifiers above. The configs and source define architectures/training settings, not trained weights. The dataset config also says `dataset_edition: pending_official_selection` and `local_dataset_allowed: false`. There is no basis to display a predicted mask, area, or volume.

### Training and validation evidence

The repository includes generic training/checkpoint helpers and U-Net notebook scaffolds, but no reconstructible MRI CNN training source or trained U-Net export was identified. Configured epoch counts and split ratios are plans/configuration, not evidence that a run occurred. Historical result CSVs exist. `fusion_config.json` records AUC values `0.9476` and `0.934` for entries named `A_tcga` and `B_ucsf`, but the report cannot establish the underlying evaluation protocol, independence, or reproducibility; those values must not be attributed to the standalone CNNs or represented as clinical validation. No independent test results were recomputed.

## 3. Why checkpoints do not load in the current application

1. **Runtime dependencies are absent.** The inspected `.venv` and `.venv312` (Python 3.12.10) have no `torch`, `torchvision`, `MONAI`, or `safetensors`; `.venv` also lacks scikit-learn. `.venv_tcga` has scikit-learn 1.6.1 and joblib 1.6.0 for the fusion artifact inspection, but no `torch`, `torchvision`, or MONAI.
2. **The generic loader expects a different file structure.** `src/brain_tumor_ai/training/checkpoint.py::load_checkpoint` indexes `checkpoint["model_state"]`, while the MRI `.pt` artifacts are raw state mappings. Passing these files to that helper will not satisfy its expected wrapper.
3. **The classifier constructors are missing.** The available `UNet2D`/`UNet3D` classes have different channel counts and output heads from the classifier checkpoints. Substituting them would be an architecture mismatch, not a fix.
4. **Dependencies are not the only blocker.** Installing PyTorch does not supply the missing classifier source, class mapping, image/volume preprocessing, or evaluation evidence.
5. **Fusion artifacts need feature vectors.** Their serialized preprocessing can be loaded, but neither fusion model can classify an MRI image/volume alone. Required non-image values and the upstream CNN logit contract must be available.

The generic loader uses `torch.load(..., weights_only=False)`; do not use it on untrusted checkpoint files. Any future loader should use a safe state-dict loading path where supported, verify the expected tensor keys/shapes, and fail closed on mismatch.

## 4. Compatibility matrix

| Model/artifact | Classification | Rationale / activation condition |
|---|---|---|
| `grade_cnn2d_fold0.pt` … `grade_cnn2d_fold4.pt` (both checkpoint and identical exported copies) | **Architecture reconstruction required** | Strong ResNet-18 topology evidence, but no verified constructor, complete preprocessing/slice policy, full label map, output semantics, or strict load test. |
| `idh_cnn_fold0.pt` … `idh_cnn_fold4.pt` (both checkpoint and identical exported copies) | **Not recoverable with available information** | Architecture and complete volume contract absent; shape/key metadata alone cannot uniquely reconstruct inference behavior. |
| `fusion2d_lr.joblib` (two identical copies) | **Compatible after dependency installation — feature-fusion only** | Estimator structure was inspected; requires 34 features including CNN logit and clinical/omics values. Not an MRI-only predictor. |
| `fusion_lr.joblib` (two identical copies) | **Compatible after dependency installation — feature-fusion only** | Estimator structure was inspected; requires 7 features including CNN logit and clinical/MGMT values. Not an MRI-only predictor. |
| Project `UNet2D` / `UNet3D` | **Not recoverable as trained models: weights unavailable** | Source/config exists, but no matching trained segmentation checkpoint, selected dataset, or verified segmentation evaluation was found. |

**Ready for genuine standalone MRI inference: none.** A dependency install alone does not change that conclusion.

## 5. Dependency installation

The project supports Python `>=3.11,<3.13`. The MRI 3D requirements file pins `torch==2.11.0+cu130`, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1, nibabel 5.4.2, and SciPy 1.16.3. It does not pin `torchvision` or MONAI. The main project declares Torch and MONAI only under the optional `medical` extra; it does not declare torchvision.

For an isolated **Windows, Python 3.12, CUDA 13.0** environment matching the MRI requirements and adding the torchvision version paired with the official PyTorch 2.11 release:

```powershell
py -3.12 -m venv .venv-mri
.\.venv-mri\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r models/checkpoints/irm_3d/requirements_irm.txt torchvision==0.26.0+cu130
python -c "import torch, torchvision, nibabel; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

The official CUDA 13.0 indexes list Windows CPython 3.12 wheels for `torch 2.11.0+cu130` and `torchvision 0.26.0+cu130`. This command installs CUDA wheels; use it only on a system whose NVIDIA driver/GPU supports that runtime. It was **not run** during this audit. A CPU-only install must use the matching official CPU wheel index and should be tested in a separate environment; do not install CUDA wheels just to satisfy the dependency check.

For the project’s general optional medical dependencies (not a substitute for the pinned MRI environment, and not sufficient to add torchvision):

```powershell
python -m pip install -e ".[medical]"
```

Official wheel indexes: [PyTorch CUDA 13.0 torch wheels](https://download.pytorch.org/whl/cu130/torch/) and [torchvision wheels](https://download.pytorch.org/whl/cu130/torchvision/).

## 6. Recommended recovery plan

### Genuine MRI 2D classification

1. Recover the original classifier source or authoritative training implementation, checkpoint provenance, and exact transforms. Confirm that a strict state-dict load against the candidate ResNet-18 implementation succeeds for all five folds; do not accept a non-strict load as compatibility evidence.
2. Recover the full label encoder/map, threshold or multiclass rule, activation, calibration method, input color/intensity handling, normalization constants, and training-time slice-selection/aggregation procedure. Define an inference-time slice policy that does not depend on unavailable ground-truth tumor masks.
3. Reproduce preprocessing on documented sample inputs and verify tensor dimensions/ranges against training artifacts. Record checkpoint hashes, software versions, and preprocessing manifest.
4. Evaluate with patient-level, independent test data and report appropriate class-wise metrics, uncertainty/calibration, and confidence intervals. Reproduce the historical protocol before enabling user-facing inference; do not infer validity from fold files or old CSVs.
5. Only then implement a standalone classifier service that stores model/version, preprocessing, class probabilities, and examination association. Keep the UI in an inconclusive state on missing modality, invalid image, or model failure.

### Genuine tumor segmentation

1. Obtain a legally usable, documented MRI dataset with expert segmentation labels and a fixed modality/region convention. The current config’s pending dataset selection and absent weights are blockers.
2. Choose and document one segmentation architecture and its exact input-channel, geometry, spacing/orientation, normalization, crop/pad, label, and output contracts. The existing U-Nets are candidates for training, not pretrained models.
3. Train with patient-level train/validation/test separation; tune only on training/validation data. Evaluate on held-out patients using region-specific Dice/IoU and boundary/volume metrics, and record limitations.
4. Export a versioned checkpoint with architecture/config/preprocessing/label manifest. Add strict load and shape tests, plus tests for missing channels and corrupted volumes.
5. Integrate segmentation independently from classification. Until compatible trained weights and validation evidence exist, the application should clearly report segmentation unavailable and must not draw a mask or report tumor measurements.

## Evidence references

- Checkpoint/config metadata: `models/checkpoints/irm_2d/fusion2d_config.json`, `models/checkpoints/irm_3d/config_irm.json`, `models/checkpoints/irm_3d/fusion_config.json`, and `models/checkpoints/irm_3d/requirements_irm.txt`.
- Segmentation source/config: `src/brain_tumor_ai/models/unet2d.py`, `src/brain_tumor_ai/models/unet3d.py`, `src/brain_tumor_ai/preprocessing/pipeline.py`, `configs/unet2d.yaml`, `configs/unet3d.yaml`, and `configs/data.yaml`.
- Loader and runtime compatibility reporting: `src/brain_tumor_ai/training/checkpoint.py` and `src/brain_tumor_ai/data/mri_dataset_testing.py`.
- Historical outputs (not independently validated here): `models/checkpoints/irm_2d/results_2d.csv`, `models/checkpoints/irm_3d/results_ml.csv`, and `models/checkpoints/irm_3d/results_final.csv`.
