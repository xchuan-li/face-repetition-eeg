"""Paths and analysis parameters.

Every number here comes from the group's preregistration (detailed version,
Govaart et al. 2022 template); the item number is given in brackets.
Change a value only together with a note in README.md under "Deviations".
"""

import os
from pathlib import Path

# --- Paths -----------------------------------------------------------------
# Raw BIDS data (ds000117) and all derived files live outside the repository.
BIDS_ROOT = Path(os.environ.get("FACEREP_BIDS", "~/mne_data/ds000117")).expanduser()
DERIV_ROOT = Path(
    os.environ.get("FACEREP_DERIV", "~/mne_data/ds000117-derivatives/face-rep")
).expanduser()

SUBJECTS = [f"{i:02d}" for i in range(1, 17)]
RUNS = [f"{i:02d}" for i in range(1, 7)]


def raw_path(sub, run):
    return (BIDS_ROOT / f"sub-{sub}" / "ses-meg" / "meg"
            / f"sub-{sub}_ses-meg_task-facerecognition_run-{run}_meg.fif")


def events_path(sub, run):
    return (BIDS_ROOT / f"sub-{sub}" / "ses-meg" / "meg"
            / f"sub-{sub}_ses-meg_task-facerecognition_run-{run}_events.tsv")


def deriv_dir(sub):
    d = DERIV_ROOT / f"sub-{sub}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# --- Conditions [17] ---------------------------------------------------------
CONDITIONS = {
    "IniFF": 5, "ImmFF": 6, "DelFF": 7,
    "IniUF": 13, "ImmUF": 14, "DelUF": 15,
    "IniSF": 17, "ImmSF": 18, "DelSF": 19,
}
STIM_DELAY = 0.034          # s, projector delay reported by Wakeman & Henson [23]

# --- Continuous data [24-28] -------------------------------------------------
L_FREQ, H_FREQ = 0.1, 40.0  # band-pass, zero-phase FIR, each run separately [27]
SFREQ = 250.0               # Hz after resampling [25]
FLAT_SD = 0.1e-6            # V; a channel with a smaller SD is flat [28]
SD_RATIO = 3.0              # bad if SD > 3 x median SD of all EEG channels [28]
ICA_L_FREQ = 1.0            # high-pass of the copy used to fit ICA [27]
ICA_METHOD = "fastica"
ICA_N_COMPONENTS = 0.99     # explained variance [28]
ICA_SEED = 97
EOG_CHANNELS = ["EOG061", "EOG062"]   # EOG061 = HEOG, EOG062 = VEOG
EOG_Z = 3.0                 # z-score threshold of find_bads_eog [28]

# --- Epochs [28-30] ----------------------------------------------------------
TMIN, TMAX = -0.2, 0.8
BASELINE = (-0.2, 0.0)
REJECT_PTP = 150e-6         # V, peak-to-peak on any EEG channel [28]

# --- Distances and statistics [18, 19, 32-36] --------------------------------
WINDOW = (0.1, 0.6)         # confirmatory window [18]
EXPLORE_WINDOW = (0.6, 0.8) # exploratory extension [36.3]
MIN_TRIALS = 15             # per main condition and initial subset [35]
N_PERMUTATIONS = 10_000
ALPHA = 0.05
STATS_SEED = 97

# Conditions whose artifact-free trial count decides exclusion [35]
EXCLUSION_CONDITIONS = [
    "IniFF", "IniUF", "ImmUF", "DelUF", "IniSF", "ImmSF", "DelSF",
    "IniUF_imm", "IniUF_del", "IniSF_imm", "IniSF_del",
]
