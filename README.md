
# NeuralForge — Self-Supervised Representation Learning

NeuralForge is a research-oriented PyTorch framework for implementing and comparing **SimCLR, BYOL, and MoCo** on image datasets. It includes reusable model code, Google Colab notebooks, downstream evaluation, visualization, tests, and a Streamlit research dashboard.

> The repository is an implementation scaffold with runnable baseline components. Results are not pre-populated: run the notebooks to generate real measurements.

## Research workflow

1. Prepare CIFAR-10 / CIFAR-100 / STL-10.
2. Train a supervised ResNet baseline.
3. Pretrain SimCLR, BYOL, and MoCo on unlabeled images.
4. Freeze each encoder and evaluate with linear probing and k-NN.
5. Fine-tune using 10%, 25%, 50%, and 100% labeled subsets.
6. Visualize embeddings with t-SNE and UMAP.
7. Compare results and inspect them in Streamlit.

## Repository structure

```text
configs/             YAML experiment configurations
neuralforge/         Reusable PyTorch modules
  data/              datasets and augmentations
  models/             SimCLR, BYOL, MoCo, backbones, heads
  losses/             NT-Xent, BYOL, InfoNCE
  training/           builders and training engine
  evaluation/         feature extraction and probes
  visualization/      t-SNE / UMAP
notebooks/            Google Colab notebooks
app/                  Streamlit dashboard
tests/                unit tests
outputs/              generated checkpoints, figures and results
```

## Google Colab quick start

1. Upload or clone this repository into Colab.
2. Open `notebooks/00_setup_and_data.ipynb`.
3. Run notebooks in numerical order.
4. In notebook 00, set `PROJECT_DIR` to the cloned repository path and optionally mount Google Drive for persistent outputs.

For a GitHub repository, replace the clone URL in the notebook with your own repository URL.

## Local setup

```bash
git clone <your-repository-url>
cd NeuralForge
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Train an algorithm:

```bash
python train.py --config configs/simclr.yaml
python train.py --config configs/byol.yaml
python train.py --config configs/moco.yaml
```

Evaluate a trained encoder:

```bash
python evaluate.py --config configs/simclr.yaml --checkpoint outputs/checkpoints/simclr_best.pt
```

Launch dashboard:

```bash
streamlit run app/streamlit_app.py
```

Run tests:

```bash
pytest -q
```

## Important implementation notes

- **SimCLR:** two augmented views, shared encoder/projector, NT-Xent loss.
- **BYOL:** online and target networks, predictor, stop-gradient targets, EMA target updates.
- **MoCo:** query/key encoders, momentum updates, negative queue, InfoNCE loss.
- The CIFAR stem replaces the standard ResNet initial convolution and max-pooling to preserve spatial information.
- SSL pretraining loaders intentionally ignore labels for the self-supervised objective.
- The evaluation utilities use held-out test labels only for final reporting. Use a validation split for hyperparameter selection in rigorous experiments.
- For a fair comparison, use the same data splits, backbone, input resolution, training budget, and labeled subsets.

## Compute guidance

Start with ResNet-18, CIFAR-10, 32×32 images, batch size 64 or 128, and 10–20 epochs to verify the pipeline. Then scale training. Colab GPU availability and memory vary; reduce batch size if CUDA out-of-memory errors occur. Save checkpoints to Google Drive to avoid losing work when a Colab runtime disconnects.

## Limitations / research cautions

This is an educational research implementation, not a bit-for-bit reproduction of the original papers. Hyperparameters and architecture details differ from canonical large-scale ImageNet recipes. In particular, BYOL target BatchNorm buffer handling and MoCo key-encoder behavior should be validated in experiments. Report all configuration details and multiple seeds before drawing research conclusions.

## References

- Chen et al., *A Simple Framework for Contrastive Learning of Visual Representations* (SimCLR), ICML 2020.
- Grill et al., *Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning* (BYOL), NeurIPS 2020.
- He et al., *Momentum Contrast for Unsupervised Visual Representation Learning* (MoCo), CVPR 2020.
