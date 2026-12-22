# NeuralForge Architecture

## System overview

The repository separates data preparation, self-supervised pretraining, representation evaluation, analysis, and presentation. The diagram shows the intended experiment flow; the Streamlit dashboard reads committed benchmark artifacts rather than training models.

```mermaid
flowchart TD
    A["CIFAR-10 dataset"] --> B["Data pipeline"]
    B --> C["Augmented views"]
    C --> D1["SimCLR"]
    C --> D2["BYOL"]
    C --> D3["MoCo"]
    D1 --> E1["ResNet-18 encoder"]
    D2 --> E2["Online / target ResNet-18"]
    D3 --> E3["Query / key ResNet-18"]
    E1 --> F1["NT-Xent objective"]
    E2 --> F2["Bootstrap regression + EMA"]
    E3 --> F3["InfoNCE + momentum queue"]
    F1 --> G["Best checkpoints + run manifests"]
    F2 --> G
    F3 --> G
    G --> H["Frozen feature extraction"]
    H --> I1["Linear probe"]
    H --> I2["Cosine k-NN"]
    I1 --> J["Seed-wise metrics"]
    I2 --> J
    J --> K["Aggregation: mean ± sample SD"]
    K --> L["CSV + research report"]
    L --> M["Streamlit Benchmark Studio"]
```

## Component responsibilities

| Component | Responsibility |
|---|---|
| `configs/` | Method-specific hyperparameters and experiment settings |
| `neuralforge/data/` | Dataset loading, deterministic splits, and image augmentations |
| `neuralforge/models/` | ResNet backbone, projection/prediction heads, and SSL method wrappers |
| `neuralforge/losses/` | NT-Xent, BYOL regression, and InfoNCE objectives |
| `neuralforge/training/` | Method construction, optimizer creation, training loops, checkpointing |
| `neuralforge/evaluation/` | Frozen feature extraction, linear probing, and k-NN |
| `neuralforge/visualization/` | Embedding and representation visualizations |
| `notebooks/` | Colab experiment workflows |
| `docs/benchmark_results.csv` | Seed-level and aggregate downstream results |
| `docs/benchmark_report.md` | Research interpretation and limitations |
| `app/streamlit_app.py` | Interactive read-only benchmark dashboard |

## Data and evaluation boundaries

1. Self-supervised pretraining uses the training images without class labels for the SSL objective.
2. The supervised baseline and downstream probes use labels only in their respective evaluation workflows.
3. The linear probe trains a classifier on frozen representations; the encoder is not fine-tuned by the probe.
4. k-NN compares normalized feature representations using cosine distance.
5. Aggregation groups results by method and downstream metric across pretraining seeds.

## Dashboard deployment

Streamlit Community Cloud configuration:

- Repository: `Snehal1808/NeuralForge`
- Branch: `main`
- Main file: `app/streamlit_app.py`
- Dependencies: root `requirements.txt`

The dashboard expects `docs/benchmark_results.csv` and optionally renders `docs/benchmark_report.md`. It does not require model checkpoints or GPU access.

## Reproducibility notes

Store each run's resolved configuration, random seed, software versions, training metrics, checkpoint hash, and evaluation manifest. Do not treat an ephemeral Colab runtime as durable storage.

The current benchmark is exploratory: three pretraining seeds per method, repeated use of the official CIFAR-10 test set, and an earlier seed-42 baseline whose exact protocol parity should be verified. See [benchmark_report.md](benchmark_report.md).
