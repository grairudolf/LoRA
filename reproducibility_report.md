# Reproducibility Report: LoRA on Compact Transformer Classifiers

## Objective and Scope

This project reproduces the central claim of LoRA (Hu et al., 2022): low-rank parameter updates can approach full fine-tuning quality while training a small fraction of parameters. The reproduction target here is not the original large-scale GPT setting, but a controlled adaptation to compact encoder models for text classification, where implementation choices are explicit and measurable. The study compares three training regimes: full fine-tuning, frozen backbone (head-only), and from-scratch LoRA adaptation.

The implementation intentionally avoids prebuilt LoRA adapters in the main path. LoRA is implemented directly by wrapping selected `nn.Linear` modules with a residual low-rank update:

\[
W' = W + \frac{\alpha}{r}BA
\]

where `A` and `B` are trainable rank-`r` factors and the base matrix `W` remains frozen.

## Experimental Protocol

Two forms of variation are included:

1. Rank sensitivity on SST-2 (`r=4` vs `r=8`).
2. Baseline comparison on AG News (`frozen_backbone`, `full_finetune`, `lora`).

All runs are fully config-driven via YAML files in `configs/`. Each config records model choice, optimization hyperparameters, LoRA settings, deterministic behavior, and logging backend. The training stack uses PyTorch + Hugging Face Transformers and Datasets, with MLflow for run metadata and metric logging. Reproducibility controls include fixed seeds and deterministic settings in PyTorch/CUDA where available.

Metrics use accuracy for sequence classification tasks. For each run, the system logs train loss at fixed step intervals and evaluates on validation/test split at the end of each epoch. The best checkpoint is chosen by the configured main metric and serialized with a summary JSON that includes trainable parameter counts and percentage of trainable weights.

## What Matched the Paper

The reproduction aligns with the paper on three core points. First, LoRA updates are structurally low-rank and added to frozen pretrained weights rather than replacing base parameters. Second, trainable parameter count is reduced substantially compared with full fine-tuning; this is measured directly per run to avoid ambiguity. Third, adapter placement is confined to attention projections (query/value-style modules), consistent with parameter-efficient adaptation principles emphasized by LoRA.

The engineering behavior also mirrors the paper’s practical motivation. Because backbone weights are frozen, optimizer state and gradient updates are limited to a small subset of tensors, reducing memory pressure and computational overhead. In applied systems, this directly improves iteration speed and allows maintaining multiple task adapters without duplicating full model copies.

## Divergences and Ambiguities

Several divergences from the original publication are expected and important for interpretation.

1. **Model family mismatch**: The original paper emphasizes larger generative architectures; this project uses compact sequence classifiers for tractability.
2. **Task mismatch**: GLUE and generative benchmarks in the paper are replaced (or complemented) by SST-2 and AG News configurations.
3. **Adapter placement details**: Paper-level descriptions do not always map one-to-one onto each backbone’s internal module names. This project operationalizes placement as DistilBERT attention projections (`q_lin`, `v_lin`), which is reasonable but still a choice.
4. **Hyperparameter completeness**: The paper reports broad results but not every practical tuning detail for each downstream adaptation setup. Learning rate, warmup ratio, and rank/grid breadth remain under-specified for strict reproduction.

These gaps are documented in the project’s gap-analysis table so performance differences are interpreted as methodological, not merely “error.”

## Sensitivity and Practical Lessons

The most sensitive knobs in this setup are expected to be learning rate, LoRA rank, and adapter placement. In parameter-efficient methods, quality can degrade rapidly if learning rate is not scaled appropriately for the reduced trainable subspace. Rank typically trades quality for efficiency: higher rank increases capacity and trainable parameters, but may reduce the memory/speed advantage that motivates LoRA. Placement controls representational leverage; adapting only attention projections may underfit some tasks relative to adding MLP projections, while broader placement increases cost.

For real-world ML systems, three lessons emerge. First, reproducibility requires explicit config capture and immutable run records; narrative descriptions in papers are insufficient for engineering-grade replication. Second, parameter count reporting should be mandatory for adapter papers because performance alone hides deployment trade-offs. Third, deterministic training options are valuable but not absolute; even with fixed seeds, hardware/library differences can produce small metric variance, so multi-seed reporting is preferable for final claims.

## Conclusion

This reproduction provides a transparent, code-level operationalization of LoRA with explicit assumptions and measurable baselines. It is best viewed as a methodological replication scaffold: robust enough to test the paper’s core mechanism and compare adapter efficiency against standard baselines, while clearly marking where exact paper parity is constrained by missing details or architecture/task differences. The project is designed so that additional ablations (rank, learning rate, placement) can be added with minimal code changes, enabling a principled extension from reproduction to empirical analysis.
