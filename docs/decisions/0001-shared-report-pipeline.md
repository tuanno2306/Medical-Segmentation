# 0001 Shared pipeline for report experiments

## Context

The historical branches use different split, model configuration, and metric conventions.

## Decision

Extend the main train and evaluate entry points. Use the committed split manifests for
Kvasir-SEG and checkpoint preprocessing at evaluation. Report macro and micro metrics
under different names. Select checkpoints by validation Dice. Use local paired directories
for external evaluation.

## Consequences

Historical results require the original split, configuration, and checkpoint to establish
comparability. Legacy weights without config can be evaluated with explicit preprocessing.
Training saves the resolved configuration and split hashes with each checkpoint.

## Alternatives

Merging either training pipeline wholesale would duplicate entry points and change the
baseline contract. The shared pipeline ports each required experiment setting instead.
