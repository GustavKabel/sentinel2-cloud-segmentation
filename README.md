# Spectral Band Selection, Loss Optimization, and Learning Rate Scheduling for Cloud Segmentation

**Course:** Deep Learning for Data Visual Recognition — Group 02  
**Authors:** Gustav Helbo Kabel, Albert Vibe Hjelmborg, Julian Brask Christensen

Code repository for semantic segmentation of clouds and cloud shadows on the **Sentinel-2 KappaZeta** dataset using an ImageNet-pretrained **ResNet-50 U-Net** with variance-preserving `conv1` input surgery. All models mask `0: Missing / Invalid` and `5: Undefined` pixels via `ignore_index = -100` and evaluate on the four active classes (**Clear**, **Cloud Shadow**, **Semi-transparent Cloud**, and **Cloud**).

## Notebooks

All notebooks retain most of their saved execution outputs (training logs, learning curves, confusion matrices, and qualitative predictions) so they can be reviewed directly on GitHub without re-running.

| File | Stage | Description | Report Reference |
| :--- | :---: | :--- | :--- |
| `notebooks/00_data_exploration_and_stats.ipynb` | Data | Defines `Sentinel2CloudMaskDataset`, computes training-set per-band Z-score statistics (`GLOBAL_MEAN`, `GLOBAL_STD`), visualizes RGB/mask samples, and verifies class and split distributions. | Section 3.1, Table 1 |
| `notebooks/01_E0_baseline_and_sanity_checks.ipynb` | E0 | Implements 13-band `conv1` input surgery, pre-training sanity checks, learning-rate sweep, and the 3-seed Cross-Entropy baseline. | Sections 3.2–3.4, 4.1 |
| `notebooks/02_E1_loss_optimization.ipynb` | E1 | Adds `MaskedSMPLoss` and compares Weighted Cross-Entropy, Dice, and Jaccard losses against standard Cross-Entropy. | Sections 3.4, 4.2, Table 2 |
| `notebooks/03_E2_spectral_band_ablation.ipynb` | E2 | Evaluates 3-, 4-, 5-, and 6-band spectral subsets (`RGB`, `RGB+NIR`, `+Cirrus`, `+SWIR`) against all 13 bands across three seeds. | Sections 3.4, 4.3, Table 3 |
| `notebooks/04_E3_lr_scheduling.ipynb` | E3 | Screens peak learning rates and trains the 4-band `RGB+NIR` model with 1-epoch linear warmup and cosine annealing across three seeds. | Sections 3.4, 4.4 |
| `notebooks/05_diagnostics_and_test_evaluation.ipynb` | Eval | Audits parent-scene split overlap, inspects `encoder.conv1` per-band L2 norms and weight shifts, and runs final evaluation on the test set. | Sections 3.1, 4.3, 4.4, Table 4 |

## Dataset

The pre-split Sentinel-2 KappaZeta archive (`dataset_splits.tar`, containing `train/`, `val/`, and `test/` `.nc` tiles) is hosted on Google Drive.

- **Dataset Folder:** [Google Drive Folder (`dataset_splits.tar`)](https://drive.google.com/drive/folders/14cebeEeN25blIhbITt8qxj2J9Hsqfyf-?usp=sharing)