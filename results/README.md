# Numerical results and experiment settings

These CSVs provide the numerical details for the paper's experimental figures and the consolidated SynthSAEBench summary. Files use UTF-8 and comma separators. Blank cells mean the field was not recorded in the exported source; they do not mean zero. Each row is an individual recorded evaluation. No new evaluations were run for this export.

## Files and corresponding figures

| File | Contents | Paper artifact |
| --- | --- | --- |
| synthsae_summary.csv | Full-precision recovery, sparsity, dead-latent metrics, and exposures for 21 original-recipe seed results (seeds 0–2), three modified seed-0 recipes, and the separate continuous BeFOND run (25 rows) | Final-recovery bars, original-versus-modified bars, and consolidated summary |
| synthsae_learning_curves.csv | All 133 plotted checkpoints, including 23 from the continuous BeFOND run; exact decoder/prior sample counts | Three-panel MCC, Macro F1, Rare F1 learning curves |
| synthsae_geometry.csv | 12 original or recipe-matched reproduction checkpoints | Natural/Euclidean inference-and-learning ablation |
| superposition.csv | 126 method/dimension/seed results (seeds 0–2); recipes, separate decoder/prior counts, and stopping status | Main superposition baseline figure |
| off_diagonal.csv | 24 full, zero-off-diagonal, suppressive, and excitatory results; recipes, separate decoder/prior counts, and stopping status | Appendix lateral-interaction ablation |
| synthsae_beta_prior_cap.csv | Each seed's results and learned mean prior across beta and prior-cap settings; 72 rows | Rolling-prior and prior-cap sweep |
| synthsae_frequency_quintiles.csv | Coverage and F1, run identities, and frequency-bin boundaries; 35 rows | Recovery across feature-frequency bins |
| archived_full_width.csv | 24 checkpoints from the earlier full-width comparison, including dead counts | Earlier recovery trajectory retained separately as archival data |
| experiment_settings.csv | Generator settings and source revisions, shared training settings, original setting-table records, selected BeFOND recipes, and modified-baseline recipes; 149 rows | Experimental setup |
| gemma_selected_configs.json | Original 12 selected Gemma evaluations, public model and training settings, and measured scores. The shared record gives the checkpoint step, token budget, whitening and runtime for all 12 fits. | Earlier three-seed Gemma table |
| gemma_training_times.csv | Recorded training-session times, run identities, hardware, and inference horizons; 5 rows | Gemma training-time table |
| 50m-l0-sweep-results.csv | 48 Gemma-2-2B layer-12 baseline evaluations, including training sparsity and sparse-probing/RAVEL metrics; recovered from the existing david_l0_sweep.csv export, with all 576 displayed metric values verified against the table | SAEBench 50M-token sparsity-sweep table |
| gemma_absorption.csv | 17 completed absorption evaluations | Archival supplementary data; absorption section removed from the paper |
| gemma_absorption_comparison.csv | Recorded cross-method absorption comparison | Archival supplementary data; absorption section removed from the paper |

The [32K fast-backend comparison](gemma_fast_backend.csv) records a 50M-token Gemma run on one H200 for each backend, with the same seed and plain ETD1. End-to-end time includes the live Gemma forward pass.

## Metrics and counts

- `d` is input dimension; `K` is learned width and `K_star` is generating width.
- `mcc` is dictionary mean correlation coefficient. `macro_f1` is the mean activation F1 over generating features after positive-cosine one-to-one matching. `rare_f1` restricts that mean to the least frequent quarter, defined using 500,000 independent frequency-reference examples with seed 315031.
- `mean_l0` is mean active-latent count per example. A latent is dead if inactive on all evaluation examples. Full-width BeFOND/MF use posterior probability greater than 0.5; full-width SAE baselines use positive native activations.
- Full-width metrics use 1,000,000 held-out examples with seed 49100, including the MF seed-0 reevaluation used by Table 4. Geometry uses 32,768 validation examples, seed 813011, 100 inference steps, and probability greater than 0.5.
- `decoder_examples` and `prior_examples` count distinct training roles, not their sum. Monitoring and auxiliary exposure are not automatically included. MP/ReLU-L1 additionally used 19M monitoring examples in the full-width comparison.
- `support_f1` in the superposition files is the recorded native F1 metric; it is not relabeled as the full-width `macro_f1`.
- All decimals retain the available source precision. The PDF rounds values for readability. CSV settings inherited from the earlier tables retain LaTeX notation and their recorded precision.

## Run identity and trajectories

The seed-0 best-result BeFOND run ends at MCC 0.8985590934753418, Macro F1 0.9703451032142347, Rare F1 0.9553923883471426, mean L0 36.033549, and 1 dead latent. The continuous run ends at MCC 0.897362232208252, Macro F1 0.9701387698966539, Rare F1 0.9482029890871169, mean L0 35.700392, and 0 dead latents. Each uses 181,819,392 decoder examples and 18,180,096 prior examples. They are separate seed-0 runs, not independent-seed replicates to average together. The main bars average the original-recipe seeds 0–2. Their pointwise 95% Student-t intervals use df=2 and are conditional on the already-selected recipes and seed-0 results; they do not include hyperparameter-selection uncertainty.

The older archived BeFOND run ends at MCC 0.8932 (rounded), with 204.8M decoder and 20.48M prior examples. Its metrics and settings are retained as archival data and are not used for the current best-result row.

The learning-curve CSV follows the plotted fixed windows: baseline checkpoints through 10M, after 10M through 50M, and beyond 50M come from separate matching-recipe runs retaining their full-budget schedules. They are not one continuous trajectory. BeFOND's 23 checkpoints come from one continuous run. The plotted axis is piecewise linear: equal horizontal intervals correspond to 1M samples below 10M, 5M from 10M to 50M, and 25M above 50M.

The black BeFOND curve in the baseline superposition figure uses selected recipes. The off-diagonal comparison uses matched learning rates and beta within each dimension; these differ from the baseline figure at d=256,384,512. Excitatory runs at d=1024 and 1536 stopped early. Per-run records preserve status and exposure. Geometry arms are separately tuned, with reproduction checkpoints identified explicitly.

Gemma absorption fractions use the detected-concept denominator. Lower values are interpretable only at comparable concept representation and reconstruction; eligibility and seed details remain incomplete. These are individual evaluations, not a cross-method ranking.

Run IDs, checkpoint counts, and available code/configuration fingerprints identify the source records without local paths or credentials. The data were consolidated from the recorded evaluations underlying the corresponding manuscript figures and tables.

The current superposition and full-width exports match the individual-seed entries in Tables 3–4. MF seed 0 in the full-width summary uses the seed-49100 reevaluation (514 dead latents), replacing the older seed-2026091502 evaluation. Matching test-seed labels across runtimes does not establish byte-identical test samples. Metadata absent from the per-seed source remains blank rather than being copied from another seed.
