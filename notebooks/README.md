# Colab notebook order

1. `00_setup_and_data.ipynb` — clone/mount, install, inspect data and augmentations.
2. `01_supervised_baseline.ipynb` — train supervised ResNet-18 reference.
3. `02_simclr.ipynb` — train SimCLR.
4. `03_byol.ipynb` — train BYOL.
5. `04_moco.ipynb` — train MoCo.
6. `05_linear_probe_and_knn.ipynb` — evaluate encoders.
7. `06_label_efficiency_and_visualization.ipynb` — label subsets and embeddings.

Run 00 first. Each later notebook assumes the repository is available at `PROJECT_DIR` and uses outputs/checkpoints and outputs/results beneath it. For persistent Colab work, point `PROJECT_DIR` to a Drive folder or configure the notebook to copy outputs to Drive.
