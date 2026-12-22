# NeuralForge — Self-Supervised Representation Learning

## About

NeuralForge is a hands-on deep learning research project focused on **self-supervised visual representation learning**. It implements three influential approaches—**SimCLR, BYOL, and MoCo**—using PyTorch and a ResNet-18 backbone, then compares the representations they learn on CIFAR-10.

The project brings together model implementation, controlled experiments, downstream benchmarking, reproducibility documentation, and an interactive Streamlit experience. Its goal is to make the mechanics and practical trade-offs of modern self-supervised learning easier to inspect and understand.

**Explore the live application:** [NeuralForge Benchmark Studio](https://neuralforge18.streamlit.app/)


NeuralForge is a research-oriented PyTorch project implementing and comparing **SimCLR, BYOL, and Momentum Contrast (MoCo)** for visual representation learning. The completed CIFAR-10 benchmark evaluates frozen ResNet-18 representations using linear probing and cosine k-nearest-neighbor (k-NN) classification across three independent pretraining seeds.

> **Benchmark snapshot:** 9 independent SSL pretraining runs (3 methods × seeds 42, 123, 2026), 20 epochs per run. SimCLR achieved the strongest mean downstream results in this specific CIFAR-10 / ResNet-18 setup. See the [full research report](docs/benchmark_report.md) for methodology, seed-wise results, and limitations.

**Live demo:** [NeuralForge Benchmark Studio](https://neuralforge18.streamlit.app/)  

## Results at a glance

Mean ± sample standard deviation across three **pretraining seeds**. Scores are percentages; standard deviations are percentage points.

| Method | Linear-probe accuracy | Linear-probe macro-F1 | k-NN accuracy (k=20) | k-NN macro-F1 |
|---|---:|---:|---:|---:|
| **SimCLR** | **69.67 ± 1.73** | **69.51 ± 1.77** | **71.00 ± 1.32** | **70.59 ± 1.36** |
| BYOL | 55.97 ± 2.85 | 55.27 ± 2.90 | 59.91 ± 3.60 | 59.03 ± 3.77 |
| MoCo | 57.34 ± 3.11 | 56.89 ± 3.16 | 62.17 ± 2.25 | 61.43 ± 2.25 |

These are exploratory benchmark results, not a universal ranking of SSL algorithms. Only three pretraining seeds were evaluated, and the official CIFAR-10 test set was reused across experiments. Seed-42 protocol parity should be verified before publication.

## Research workflow

1. Prepare CIFAR-10 (the project also includes dataset support/configuration for CIFAR-100 and STL-10).
2. Train a supervised ResNet baseline.
3. Pretrain SimCLR, BYOL, and MoCo on unlabeled images.
4. Freeze each encoder and evaluate representations with linear probing and k-NN.
5. Explore label efficiency and embedding visualizations.
6. Compare independent pretraining seeds and aggregate benchmark results.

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
docs/                 research and benchmark documentation
```

## Google Colab

The experiment notebooks are designed for Google Colab. The completed multi-seed benchmark used CIFAR-10, ResNet-18, 32×32 images, 20 SSL epochs, batch size 128, and three pretraining seeds (42, 123, 2026). T4 GPU availability and memory vary by session.

To reproduce or extend the experiments:

1. Clone this repository in a Colab runtime.
2. Install dependencies from `requirements.txt`.
3. Run the relevant setup/data notebook.
4. Run the method-specific SSL pretraining notebook.
5. Evaluate the selected checkpoint with the linear-probe and k-NN workflow.
6. Preserve each run's configuration, manifest, training log, checkpoint audit, and evaluation outputs.

Avoid relying on an ephemeral Colab runtime as the only copy of checkpoints and logs. Download or archive artifacts after each run.

## Local setup

```bash
git clone https://github.com/Snehal1808/NeuralForge.git
cd NeuralForge
python -m venv .venv
# Windows: .venv\\Scripts\\activate
source .venv/bin/activate
pip install -r requirements.txt
```

Train an algorithm using the repository CLI:

```bash
python train.py --config configs/simclr.yaml
python train.py --config configs/byol.yaml
python train.py --config configs/moco.yaml
```

Evaluate a trained encoder:

```bash
python evaluate.py --config configs/simclr.yaml --checkpoint outputs/checkpoints/simclr_best.pt
```

Launch the dashboard and run tests:

```bash
streamlit run app/streamlit_app.py
pytest -q
```

## Method summaries

- **SimCLR:** two augmented views, shared encoder/projector, and NT-Xent contrastive loss.
- **BYOL:** online and target networks, predictor, stop-gradient targets, and EMA target updates.
- **MoCo:** query/key encoders, momentum updates, a negative-sample queue, and InfoNCE loss.

The CIFAR stem adapts ResNet for small 32×32 images. This repository is an educational research implementation, not a bit-for-bit reproduction of the original papers or their large-scale ImageNet recipes.

## Evaluation protocol and cautions

- SSL pretraining uses images without labels for the self-supervised objective.
- Downstream evaluation uses frozen features, a 50-epoch linear probe, and cosine k-NN with k=20 and distance weighting.
- The reported split is a stratified 45,000 / 5,000 split from the CIFAR-10 training set (random state 42); the official 10,000-image test set was used for reported scores.
- The linear-probe classifier seed for the later independent-pretraining runs was fixed at 42. The reported variation is pretraining-seed variation.
- The official test set was reused across experiments. Use a validation set for model selection and reserve a genuinely untouched test set for a confirmatory final evaluation.
- Three seeds are too few for strong statistical-significance claims. Mean and sample standard deviation are descriptive.
- Verify exact code/configuration parity for the earlier seed-42 runs before treating all nine runs as a perfectly controlled study.

## References

- Chen et al., *A Simple Framework for Contrastive Learning of Visual Representations*, ICML 2020.
- Grill et al., *Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning*, NeurIPS 2020.
- He et al., *Momentum Contrast for Unsupervised Visual Representation Learning*, CVPR 2020.

## Benchmark dashboard

The interactive Streamlit dashboard reads the committed benchmark table and report directly from `docs/`. It supports filtering by downstream evaluation and metric, comparing mean scores and individual pretraining seeds, viewing aggregate tables, and downloading the CSV and research report. It also accepts an optional epoch-level training-metrics CSV to plot an individual run.

Run locally:

```bash
streamlit run app/streamlit_app.py
```

For Streamlit Community Cloud, select this repository, branch `main`, and main file `app/streamlit_app.py`. The dashboard does not need model checkpoints or GPU access. See [the architecture guide](docs/architecture.md) for the system flow and deployment settings.

## Detailed report

- [Download the research report (PDF)](docs/NeuralForge_Report.pdf)
- [Read the benchmark report (Markdown)](docs/benchmark_report.md)
- [View the system architecture](docs/architecture.md)

The PDF is the shareable report artifact; the Markdown report contains the benchmark details in a version-controlled, searchable format.


## Representation playground

The Streamlit Benchmark Studio also includes a checkpoint-backed **Representation Playground**. Upload an image and one or more matching NeuralForge `*_best.pt` checkpoints for SimCLR, BYOL, or MoCo. The app extracts frozen ResNet-18 encoder features and reports cosine similarity between the original image representation and its horizontally flipped version.

This is an illustrative representation-consistency diagnostic for one image and one transformation. It is not a class prediction, accuracy metric, or substitute for the multi-seed benchmark. Checkpoints are uploaded by the visitor at runtime and are not bundled with the deployed app.
