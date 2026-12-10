# Results and limitations

## Candidate coverage and scoring

| Condition | Banks | Physical Oracle / coverage | Model Top-1 | Real Latent Oracle | Model Top-5 coverage |
|---|---:|---:|---:|---:|---:|
| All | 80 | 42 | 13 | 32 | 20 |
| ID | 40 | 29 | 11 | 23 | 16 |
| Translated layout | 40 | 13 | 2 | 9 | 4 |

38 banks contain no successful retained candidate. In another 29 banks, a successful candidate exists but the model does not select it. This separates two observable limitations within these banks without establishing how much of deployment failure each causes.

The archived source-bootstrap interval for Model Top-1 is [8.75%, 25.00%], around 16.25%. Real Latent Oracle reaches 40%, with a paired gap of +23.75 percentage points [13.75, 32.50]. Oracle results are privileged offline diagnostics. Adding a known-success reference makes all 80 banks solvable but remains a privileged intervention, not a new candidate-generation method.

## Multi-step prediction and readout

Cached native MSE grows with free-rollout horizon in DINO and LeWM. This is consistent with accumulated autoregressive error but is not causal proof of the dominant planning failure. Different encoders have different error scales. Reliable physical ADE/FDE and JEPA multi-step diagnostics at the same scope remain N/A.

The selected SpatialConv physical Probe fits training data but fails both validation and internal-test gates: mean joint-position error is approximately 126.3 px on validation and 136.8 px on internal test. Decoding errors are not physical dynamics prediction errors, and Probe predictions are not valid future ground truth.

## Unsuccessful improvements

Stage C development successes were Original 3/16, smoothness 3/16, progress 2/16, and progress plus smoothness 2/16. The promoted Original, smoothness and progress methods each achieved 0/16 on new-seed tasks. Secondary angle or smoothness improvements cannot replace task success. Zero observed successes does not prove a zero population success rate or method equivalence.

Mean H5 visual MSE had weak source-level association with physical ranking (Spearman approximately 0.06998), Top-1 success (0.03502) and physical regret (0.11801). Marginal Action RMS had cost correlation approximately 0.07656 and failure AUROC approximately 0.52068. AUROC was defined only for 42 mixed-label banks / 33 valid proxy source groups. These retrospective measurements do not establish state-conditioned support, calibrated failure probabilities or model exploitation. The Risk-aware CEM branch was closed without a validated deployable improvement.

## What remains unexecuted or unvalidated

- Fair three-model evaluation with shared observations, histories, execution, stopping and compute.
- Formal closed-loop appearance, action-execution and dynamics OOD evaluation.
- Controlled 30% versus 100% episode-coverage training intervention under the final protocol.
- Model-only, per-iteration candidate-ranking bias on fresh source groups.
- Reliable physical decoder and physical rollout ADE/FDE.
- Independent confirmation of a planning-success improvement.

Proxy groups are not fully verified original demonstration lineages. Historical selection and repeated data inspection introduce optimism. Different checkpoint/history identities and simulator-assisted posterior generation restrict comparisons. This completed project provides auditable bounded evidence and negative results; future research requires a separate protocol and execution decision.
