# Face repetition and familiarity (EEG, ds000117)

Group project for W26M-COGEL Cognitive Neuroscience (UTN, winter 2026/27).

**Question.** Does immediate repetition move the EEG pattern of an unfamiliar face toward the pattern of famous faces at first presentation, beyond the change that scrambled faces show?

**Data.** Wakeman & Henson (2015), OpenNeuro [ds000117](https://openneuro.org/datasets/ds000117), 16 participants, 6 runs each, 70 EEG channels recorded together with MEG. The data are not stored in this repository.

## Branches

- `main`: shared skeleton.
- One branch per group member. Merge into `main` by pull request.
- This branch (`xiaochuan`): the full pipeline from raw data to group statistics, following the preregistration.

## Setup

```bash
conda env create -f environment.yml      # or use an existing env with MNE >= 1.13
conda activate mne
```

Data go to `~/mne_data/ds000117`, derived files to `~/mne_data/ds000117-derivatives/face-rep`. Both can be changed with the environment variables `FACEREP_BIDS` and `FACEREP_DERIV`. Keep them outside cloud-synced folders: one participant is about 5.2 GB.

## Run

```bash
python 00_download.py 01 02 03     # raw .fif + events.tsv of these participants
python 01_preprocess.py 01 02 03   # continuous preprocessing and epochs
python 02_distances.py 01 02 03    # cross-validated distances per participant
python 03_group_stats.py           # cluster tests and figures over all participants
python tests/test_cv_distance.py   # simulation check of the distance measure
```

`all` instead of participant numbers runs all 16. A participant with fewer than six runs on disk is processed with the runs that exist (at least two are needed).

## Pipeline

All parameters are in `config.py`, each with the item number of the preregistration (Govaart et al., 2022 template).

| Step | What | Setting | Why |
|---|---|---|---|
| 1 | Read each run | keep 70 EEG, EOG061 (HEOG), EOG062 (VEOG), ECG063, STI101; drop MEG | MEG is not analysed; EOG is needed to find eye components |
| 2 | Events | from `events.tsv`; checked against STI101 | `events.tsv` is 37 samples (33.6 ms) later than STI101 in every run, so the 34 ms projector delay is already corrected and is **not** added again |
| 3 | Filter | 0.1–40 Hz zero-phase FIR, each run | the familiarity effect is a slow potential after 250 ms; a 1 Hz high-pass would weaken it |
| 4 | Resample | 1100 → 250 Hz | after a 40 Hz low-pass, 250 Hz keeps the signal |
| 5 | Bad channels | flat (SD < 0.1 µV) or SD > 3 × median, per run; union over runs | |
| 6 | Concatenate runs | `mne.concatenate_raws`; epochs that cross a boundary are dropped | ICA is fitted on all runs together; each epoch keeps its run label for cross-validation |
| 7 | ICA | FastICA on a 1 Hz high-pass copy, 99 % variance, seed 97; components with \|z\| > 3 against EOG061 or EOG062 removed from the 0.1–40 Hz data | slow drifts disturb the ICA fit, so only the fit uses the 1 Hz copy |
| 8 | Interpolate | spherical splines | every participant keeps all 70 channels |
| 9 | Re-reference | average of 70 EEG channels | online reference was the nose |
| 10 | Epochs | −200 to 800 ms, baseline −200 to 0 ms | |
| 11 | Reject | peak-to-peak > 150 µV on any EEG channel | |
| 12 | Exclude participant | any main condition or initial subset < 15 trials | |

Conditions are not pooled. Each initial presentation is labelled by how its image was repeated later (`IniUF_imm`, `IniUF_del`, …), using the `stim_file` column of `events.tsv`. In all 16 participants every repeat lies in the same run as its initial presentation.

### Distances and tests

For two conditions A and B, at each time point, with each run held out in turn:
d = (Ā_train − B̄_train) · (Ā_test − B̄_test) / 70, averaged over folds.
Noise in the training and test runs is independent, so d is 0 on average when A and B do not differ.

- ΔUF1 = d(IniUF_imm, IniFF) − d(ImmUF, IniFF); ΔUF2, ΔScr1, ΔScr2 likewise.
- Step 1: d(IniUF, IniFF) > 0. Step 2 (H1a): C1 = ΔUF1 − ΔScr1 > 0. Step 3 (H1b): C2 = C1 − (ΔUF2 − ΔScr2) > 0.
- Cluster-based sign-flip permutation test over 100–600 ms, 10,000 permutations, cluster-forming threshold |t(n−1)| at p < .05 (2.131 for n = 16). Each step is interpreted only if the previous one succeeded.
- Exploratory: ΔUF2 − ΔScr2; the projection version of H1a; all tests on 600–800 ms.

## Outputs (per participant, in `FACEREP_DERIV/sub-XX`)

- `sub-XX_proc-clean_raw.fif`, `sub-XX-epo.fif`, `sub-XX_ica.fif`
- `sub-XX_preproc-log.json`: STI101 check, bad channels, ICA components, trial counts, exclusion
- `sub-XX_distances.npz` and `sub-XX_distances-info.json`
- `figures/`: ICA components removed, blink before/after, drop log, ERPs of the initial presentations
- `group/group_results.json`, `group/group_timecourses.png`

## Deviations from the preregistration

1. Files are read with `mne.io.read_raw_fif` instead of MNE-BIDS. The files and channels are the same.
2. The course code of session 06 uses AutoReject. This pipeline follows the preregistration and uses only the 150 µV rule.

## References

Wakeman, D. G., & Henson, R. N. (2015). A multi-subject, multi-modal human neuroimaging dataset. *Scientific Data*, 2, 150001.
Walther, A., et al. (2016). Reliability of dissimilarity measures for multi-voxel pattern analysis. *NeuroImage*, 137, 188–200.
Maris, E., & Oostenveld, R. (2007). Nonparametric statistical testing of EEG- and MEG-data. *Journal of Neuroscience Methods*, 164, 177–190.
