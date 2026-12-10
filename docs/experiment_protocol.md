# Experiment protocols

## Training budgets and identities

| Item | Recorded protocol |
|---|---|
| DINO W4 self-training | 10,000 optimizer updates; frozen encoder, no decoder; micro-batch 8, accumulation 4, effective batch 32 |
| LeWM W4 self-training | 10,000 optimizer updates; encoder/predictor from scratch; prediction loss + 0.09 SIGReg |
| JEPA-WMs | Official checkpoint only; no self-training claim |
| DINO cov100 | Separate 10,000-update run used for P0/Stage C; history 1 |
| cov100 dataset accounting | 13,635 source trajectories, 1,446,320 windows, 320,000 sample presentations; about 0.221 window-equivalent epoch |

A 10,000-update budget does not mean official 100-epoch training was completed. W4 best, W6 self-trained and cov100 last checkpoints must not be conflated. The cov100 checkpoint SHA256 is `17194fe5a911112ecdac4ce236441204eff9263f1914db3c7c42bf52e2b22c67`.

## Historical adapted-task evaluation

DINO reports `custom_bounded_mpc`: model horizon 5, 25 consecutive controls per planning round, normally at most 3 rounds. Its formal historical table has 100 tasks per checkpoint from 7 proxy sources. Official and self-trained counts are separate.

LeWM common-task smoke uses its native CEM wrapper and 20 tasks per checkpoint. Its wrapper supports an evaluation budget, whose default is 50; common-task reproduction must explicitly select the historical 75-control budget. JEPA-WMs uses native planning, model horizon 6/context 2, retains the image decoder, and executes 6 model actions per planning step. Its stopping behavior differs from DINO.

These experiments align parts of the task/success contract, but do not provide shared observations, histories, action execution, equal compute or fully identical stopping. They are not complete official-protocol reproductions or a fair architecture ranking. Unified three-model ID success, formal OOD success and comparable latency remain N/A.

## W6 fixed-action prediction

History 3, frameskip 5; 30 correlated windows / 10 proxy sources; horizons 1, 3, 5, 10, 20. A horizon of 20 corresponds to predicting 100 controls after the history. Native-scale free and true-history single-step errors are recorded separately. The older `dino_rollout.py` is an initial diagnostic with a smaller default selection and horizon list; it is not the sole producer of the final W6 table. The paired `extract.py` workflow and final cached rows document the expanded diagnostic.

## P0 fixed posterior banks

80 banks x 32 candidates = 2,560 candidate sequences, grouped into 40 paired proxy sources. Half the banks are ID, half translated-layout. The bank manifest, action/state samples and predicted/real-latent costs are released. RGB trajectories, checkpoints and full CEM histories are excluded. Historical mean checks and success early stopping used the simulator. The 32 retained posterior samples do not exhaust each 300-candidate CEM iteration.

Statistical intervals use 10,000 archived stratified source bootstrap resamples, preserving paired conditions. The analysis was retrospective on already-viewed data, not prospective preregistration. Released `archive://` locators refer to omitted historical evidence; they are identifiers, not downloadable links.

## Stage C

248 retained episode-level records cover screening, combination, development and independent phases. The main baseline uses model-only CEM with 300 candidates, 30 elites, 30 iterations and five predictor steps. It executes 25 controls once, distinct from bounded historical MPC. Auxiliary optimizers do not have established equal forward/backward budgets.

Development: 16 tasks per promoted method. Seed-held-out evaluation: 16 new-seed tasks each for Original, smoothness and progress, with no success for any method. The split has no audited task/input/initial hash intersection with development, but it remains the same simulator/wrapper, not a new-domain test. These outcomes have now been viewed. A bootstrap difference of [0, 0] for all-zero paired results does not prove equivalence.
