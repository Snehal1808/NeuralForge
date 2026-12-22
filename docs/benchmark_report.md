# NeuralForge: Multi-Seed Self-Supervised Learning Benchmark

## Abstract

NeuralForge implements and compares SimCLR, BYOL, and Momentum Contrast (MoCo) using ResNet-18 on CIFAR-10. Each method was pretrained independently with three random seeds (42, 123, and 2026), for nine pretraining runs. Frozen representations were evaluated using a 50-epoch linear probe and cosine k-nearest-neighbor (k-NN, k=20) classification. SimCLR achieved the strongest mean downstream performance in this particular benchmark.

These results characterize this implementation and compute budget; they do not establish that SimCLR is universally superior.

## Experimental setup

| Item | Setting |
|---|---|
| Dataset | CIFAR-10 |
| Backbone | ResNet-18 with CIFAR-style stem |
| Methods | SimCLR, BYOL, MoCo |
| Independent pretraining seeds | 42, 123, 2026 |
| Pretraining runs | 9 total |
| Training budget | 20 epochs per run |
| Input resolution | 32 × 32 |
| Batch size | 128 |
| Hardware | Google Colab Tesla T4 |
| Linear probe | 50 epochs; classifier seed 42 |
| k-NN | k=20, cosine distance, distance weighting |
| Training split | Stratified 45,000 / 5,000 split from CIFAR-10 training data, random state 42 |
| Test set | Official CIFAR-10 test set (10,000 images) |

SSL pretraining uses images without labels for the self-supervised objective. Downstream evaluation extracts frozen encoder features and evaluates a linear classifier and a non-parametric k-NN classifier.

## Aggregate results

Values are mean ± sample standard deviation across the three independent pretraining seeds. Scores are percentages; standard deviations are percentage points.

| Method | Linear-probe accuracy | Linear-probe macro-F1 | k-NN accuracy | k-NN macro-F1 |
|---|---:|---:|---:|---:|
| **SimCLR** | **69.67 ± 1.73** | **69.51 ± 1.77** | **71.00 ± 1.32** | **70.59 ± 1.36** |
| BYOL | 55.97 ± 2.85 | 55.27 ± 2.90 | 59.91 ± 3.60 | 59.03 ± 3.77 |
| MoCo | 57.34 ± 3.11 | 56.89 ± 3.16 | 62.17 ± 2.25 | 61.43 ± 2.25 |

## Seed-wise accuracy

| Method | Metric | Seed 42 | Seed 123 | Seed 2026 |
|---|---|---:|---:|---:|
| SimCLR | Linear-probe accuracy | 67.68 | 70.56 | 70.78 |
| SimCLR | k-NN accuracy | 69.50 | 71.49 | 72.00 |
| BYOL | Linear-probe accuracy | 53.08 | 56.06 | 58.77 |
| BYOL | k-NN accuracy | 56.23 | 60.08 | 63.42 |
| MoCo | Linear-probe accuracy | 60.84 | 56.29 | 54.88 |
| MoCo | k-NN accuracy | 64.76 | 60.71 | 61.05 |

## Findings

1. **SimCLR leads this benchmark.** It has the highest mean accuracy and macro-F1 for both downstream evaluations.
2. **SimCLR is comparatively consistent across the observed seeds.** Its sample standard deviation is lower than BYOL's and MoCo's for both accuracy evaluations.
3. **BYOL improves across the observed pretraining seeds.** This is a pattern in these three runs, not evidence that increasing a seed value improves BYOL.
4. **MoCo is more seed-sensitive in this experiment.** Its seed-42 result is stronger than its seed-123 and seed-2026 results.
5. **The two downstream protocols are complementary.** k-NN probes local structure in the frozen feature space; linear probing measures how well a linear decision boundary uses those features.

## Limitations

- **Small seed count:** three pretraining seeds per method are insufficient for strong inferential or statistical-significance claims. Mean and sample standard deviation are descriptive.
- **Test-set reuse:** the official CIFAR-10 test set was evaluated repeatedly across methods, seeds, and analysis stages. It is not an untouched final test set for a confirmatory study.
- **Baseline parity:** seed-42 runs were produced earlier. Before publication, verify exact parity of code revision, augmentations, optimizer/scheduler, number of optimizer steps, batch size, checkpoint selection, and evaluation implementation across all seeds.
- **Fixed probe seed:** later linear-probe evaluations used classifier seed 42. Reported variation is pretraining-seed variation, not a full estimate of classifier-training randomness.
- **Implementation scope:** this is an educational research implementation, not a bit-for-bit reproduction of the original papers or their large-scale ImageNet recipes.
- **Dataset scope:** the comparison uses CIFAR-10 and one backbone. It does not establish that the ranking transfers to CIFAR-100, STL-10, ImageNet, or other architectures.
- **Training budget:** 20 epochs is a constrained budget and may not reflect each method's best achievable performance.

## Reproducibility checklist

1. Record the exact Git commit SHA and full resolved configuration for every pretraining run.
2. Verify that all nine runs used the same augmentation pipeline, optimizer/scheduler policy, batch size, number of optimizer steps, and checkpoint-selection rule.
3. Use a validation set for all model selection and hyperparameter decisions.
4. Keep the official test set untouched until a final, pre-registered evaluation.
5. Increase the number of independent pretraining seeds (at least 5–10 where compute permits).
6. Consider multiple linear-probe seeds or report probe-seed sensitivity separately.
7. Repeat the benchmark on another dataset and, if feasible, another backbone.

## Conclusion

Under the tested CIFAR-10 / ResNet-18 / 20-epoch setup, SimCLR produced the strongest and most consistent downstream representations among the three evaluated methods. BYOL and MoCo also learned useful representations, but their measured performance varied more across the three pretraining seeds. The next scientific step is to strengthen protocol parity, preserve a genuinely untouched test evaluation, and expand seed and dataset coverage.

## References

- Ting Chen, Simon Kornblith, Mohammad Norouzi, and Geoffrey Hinton. “A Simple Framework for Contrastive Learning of Visual Representations.” ICML, 2020.
- Jean-Bastien Grill et al. “Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning.” NeurIPS, 2020.
- Kaiming He et al. “Momentum Contrast for Unsupervised Visual Representation Learning.” CVPR, 2020.
