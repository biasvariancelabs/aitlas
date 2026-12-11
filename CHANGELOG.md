# v2.0.4

## Fixes
- **Change detection mode:** change detection models ignored the configured `mode`. They always trained with the binary loss and thresholded each output channel on its own, so in multiclass mode, the default, a pixel could get no class or several. The loss and the predictions now follow `mode`: softmax and argmax in multiclass mode, a threshold per channel in binary and multilabel mode. A model with `num_classes` 1 needs `"mode": "binary"`. Scores change for change detection models ([#34](https://github.com/biasvariancelabs/aitlas/pull/34)).
- **TinyCD:** with `num_classes` 1, the model applied a sigmoid to its output and AiTLAS applied another one, so with the default threshold of 0.5 every pixel was predicted as change. The model now returns logits ([#34](https://github.com/biasvariancelabs/aitlas/pull/34)).
- **Prediction threshold:** a `threshold` of 0 passed to `get_predicted` of a change detection model was replaced by the configured threshold. It is now used ([#34](https://github.com/biasvariancelabs/aitlas/pull/34)).

## Removed
- `aitlas.clustering` (k-means and PIC) and the `faiss-cpu` dependency. None of it worked with `faiss-cpu`: k-means failed, PIC needs the GPU version of faiss, and `cluster_assign` failed with an `IndexError`.
- `UnsupervisedDeepMulticlassClassifier` (DeepCluster) and `configs/eurosat/train_and_evaluate_unsupervised.json`. The model was not exported from `aitlas.models` and failed in its first epoch.
- `aitlas.tasks.unsupervised_pre_training`, an empty placeholder.

## Other changes
- The DETR docstring now cites the DETR paper instead of EfficientDet.
- The example links in the README and the documentation now point to `master` instead of an old branch.
- Added tests for the change detection fixes.

**Full Changelog**: https://github.com/biasvariancelabs/aitlas/compare/v2.0.3...v2.0.4

# v2.0.3

## Fixes
- **pandas 2 compatibility:** `SpaceNet6Dataset.prepare` and the `parcel_distribution_table` of `CropsDataset` and `BreizhCropsDataset` used `DataFrame.append`, which pandas 2.0 removed, so they failed with an `AttributeError` ([#30](https://github.com/biasvariancelabs/aitlas/pull/30)).
- **Early stopping on a plateau:** a validation loss equal to the best loss, or an improvement of exactly `min_delta`, did not count towards the patience, so training on a plateau never stopped early ([#31](https://github.com/biasvariancelabs/aitlas/pull/31)).
- **Early stopping between runs:** `fit()` kept the early stopping state of the previous run, so a second run, such as the next parameter set in `OptimizeTask`, could stop after its first validated epoch. Resuming from a checkpoint saved after early stopping fired also stopped again at once ([#32](https://github.com/biasvariancelabs/aitlas/pull/32)).

## Other changes
- Added tests for the fixes above, and removed `tests/test_dataset.py`, which tested the removed `SplitableDataset`.
- Thanks to furqan-khan07 and chenyangsu for #30 and #31.

**Full Changelog**: https://github.com/biasvariancelabs/aitlas/compare/v2.0.2...v2.0.3

# v2.0.2

## Fixes
- **Change detection evaluation:** ground truth masks resized to the model input size become soft at object borders. They were cast to integers before scoring, which removed every partially covered border pixel from both classes. Masks are now binarised at 0.5 before the metrics are computed. Scores change for datasets whose masks are resized.
- **Change detection precision:** float16 mixed precision could overflow in some change detection models (for example in the attention of CGNet) and produce NaN losses. With `automatic_mixed_precision`, training now uses bfloat16 where the GPU supports it and float32 otherwise. Evaluation always runs in float32.
- **Best checkpoint selection:** an epoch with a NaN validation loss could be kept as the best model when it was the first epoch. Such epochs are now never selected, and a validation loss of exactly 0 is no longer treated as missing.

## Other changes
- Fixed the change detection unit tests, which failed since mixed precision was added, and added tests for the fixes above.

**Full Changelog**: https://github.com/biasvariancelabs/aitlas/compare/v2.0.1...v2.0.2

# v2.0.1

## Fixes
- **Packaging:** the 2.0.0 wheel and sdist contained only `aitlas/__init__.py` and `aitlas/run.py`, so importing any subpackage (e.g. `aitlas.models`) failed after `pip install aitlas`. All subpackages are now included ([#26](https://github.com/biasvariancelabs/aitlas/issues/26)).
- **Dependencies:** setuptools is now capped below 82. setuptools 82 removed `pkg_resources`, which `fs` (a dependency of `eo-learn`) still imports, so `import aitlas.datasets` failed in fresh installs.

## Other changes
- Added a CI check that builds the sdist and wheel and verifies they contain the complete package.
- The README installation check now imports `aitlas.base`.

## Known issues
- Importing `aitlas.datasets` shows a `pkg_resources` deprecation warning from `fs`. Making `eo-learn` optional is planned for 2.1.0.

**Full Changelog**: https://github.com/biasvariancelabs/aitlas/compare/v2.0.0...v2.0.1

# v2.0.0

## What's new

### New foundation models & adapters
- Added comprehensive support for the following **foundation models**: [AnySat](https://github.com/gastruc/AnySat), [CACo](https://github.com/utkarshmall13/CACo), [Copernicus-FM](https://github.com/zhu-xlab/Copernicus-FM), [CROMA](https://github.com/antofuller/CROMA), [DOFA](https://github.com/zhu-xlab/DOFA), [Galileo](https://github.com/nasaharvest/galileo), [GASSL](https://github.com/sustainlab-group/geography-aware-ssl), [Panopticon](https://github.com/Panopticon-FM/panopticon), [Presto](https://github.com/nasaharvest/presto), [Prithvi](https://github.com/NASA-IMPACT/Prithvi-EO-2.0), [SatMAE](https://github.com/sustainlab-group/SatMAE), [SatMAE++](https://github.com/techmn/satmae_pp), [Scale-MAE](https://github.com/bair-climate-initiative/scale-mae), [SeCo](https://github.com/ServiceNow/seasonal-contrast), [TerraFM](https://github.com/mbzuai-oryx/TerraFM), [TerraMind](https://github.com/IBM/terramind)

- A table summarizing input modalities for foundation models:

| Foundation model | RGB | S1 | S2 | L8 | DEM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AnySat** | 🔴 NO | 🟢 YES | 🟢 YES (no B1, B9, B10) | 🟢 YES | 🔴 NO |
| **CACo** | 🟢 YES | 🔴 NO | 🔴 NO | 🔴 NO | 🔴 NO |
| **Copernicus-FM** | 🟢 YES | 🔴 NO | 🟢 YES | 🔴 NO | 🔴 NO |
| **CROMA** | 🔴 NO | 🟢 YES | 🟢 YES (no B10) | 🔴 NO | 🔴 NO |
| **DOFA** | 🟢 YES | 🔴 NO | 🟢 YES | 🔴 NO | 🔴 NO |
| **Galileo** | 🔴 NO | 🟢 YES | 🟢 YES (no B1, B9, B10) | 🔴 NO | 🔴 NO |
| **GASSL** | 🟢 YES | 🔴 NO | 🔴 NO | 🔴 NO | 🔴 NO |
| **Panopticon** | 🔴 NO | 🟢 YES | 🟢 YES (no B10) | 🟢 YES | 🔴 NO |
| **Presto** | 🔴 NO | 🟢 YES | 🟢 YES (no B1, B9, B10) | 🔴 NO | 🔴 NO |
| **Prithvi** | 🔴 NO | 🔴 NO | 🟢 YES (no B1, B5, B6, B7, B8, B9, B10) | 🔴 NO | 🔴 NO |
| **SatMAE** | 🟢 YES | 🔴 NO | 🟢 YES (no B1, B9, B10) | 🔴 NO | 🔴 NO |
| **SatMAE++** | 🟢 YES | 🔴 NO | 🟢 YES (no B1, B9, B10) | 🔴 NO | 🔴 NO |
| **Scale-MAE** | 🟢 YES | 🔴 NO | 🔴 NO | 🔴 NO | 🔴 NO |
| **SeCo** | 🟢 YES | 🔴 NO | 🔴 NO | 🔴 NO | 🔴 NO |
| **TerraFM** | 🔴 NO | 🔴 NO | 🟢 YES (no B10) | 🔴 NO | 🔴 NO |
| **TerraMind** | 🟢 YES | 🟢 YES | 🟢 YES | 🔴 NO* | 🟢 YES |

\* Can be added as a new modality.

### New model architectures
- **Change detection**: Added [BIT](https://github.com/justchenhao/BIT_CD), [CGNet](https://github.com/wutianyiRosun/CGNet), [ChangeFormer V6](https://github.com/wgcban/ChangeFormer), [ChangeMamba](https://github.com/ChenHongruixuan/ChangeMamba), [ChangeVIT](https://github.com/zhuduowang/ChangeViT), [CSSM](https://github.com/Elman295/CSSM), HRNet SiamConc, [SiamCRNN](https://github.com/ChenHongruixuan/SiamCRNN), [STANet](https://github.com/justchenhao/STANet), [TinyCD](https://github.com/AndreaCodegoni/Tiny_model_4_CD), and U-Net SiamConc.
- **Object detection**: [ATSS](https://github.com/sfzhang15/ATSS), [CenterNet](https://github.com/xingyizhou/CenterNet), [DETR](https://github.com/facebookresearch/detr), [EfficientDet](https://github.com/signatrix/efficientdet), [NanoDet-Plus](https://github.com/RangiLyu/nanodet), and [Sparse R-CNN](https://github.com/PeizeSun/SparseR-CNN).
- **Segmentation**: Added [FPN](https://github.com/qubvel/segmentation_models.pytorch), [MaNet](https://github.com/qubvel/segmentation_models.pytorch), [PSPNet](https://github.com/hszhao/PSPNet), [SegFormer](https://github.com/NVlabs/SegFormer), [UNet++](https://github.com/qubvel/segmentation_models.pytorch), and [UPerNet](https://github.com/qubvel/segmentation_models.pytorch).

### Key improvements & features
- **New build system**: Complete migration to `uv` and `pyproject.toml` for faster, reproducible builds.
- **Modern infrastructure**: Switched to `ruff` for ultra-fast linting and formatting.
- **Foundation model architecture**: Implemented `CompositeModel`, allowing for dynamic building of backbones, necks, decoders, heads, and data-model adapters.
- **Training**: Added Automatic Mixed Precision (AMP), early stopping on NaN loss, and state preservation (LR scheduler/checkpoints) for restarts.
- **Adapters**: Implemented specific data-model adapters for foundation models, such as Terramind, AnySat, Galileo, and Panopticon.
- **Examples**: Added Jupyter notebook examples for new foundation models and downstream tasks (e.g., change detection).

### Breaking changes
- Minimum Python version is now **3.12**.
- Removed `requirements.txt` in favor of `pyproject.toml` dependencies.
- Namespaced foundation model classes in `aitlas.models` to resolve implementation collisions.

**Full Changelog**: https://github.com/biasvariancelabs/aitlas/compare/v1.0.0...v2.0.0
