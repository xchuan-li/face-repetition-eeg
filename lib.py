"""Shared functions: events, trial labels, cross-validated distances."""

import numpy as np
import pandas as pd
import mne

import config as C


# --------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------
def read_events_tsv(sub, run):
    """Stimulus events of one run from events.tsv (button presses dropped).

    `onset` is in seconds from the first sample of the run.
    """
    df = pd.read_csv(C.events_path(sub, run), sep="\t")
    df = df[df["trial_type"].isin(C.CONDITIONS)].copy()
    df["run"] = int(run)
    return df[["onset", "trial_type", "value", "stim_file", "run"]].reset_index(drop=True)


def check_stim_delay(raw, ev):
    """Compare events.tsv onsets with STI101 triggers of the same run [23].

    Returns (offset in samples at the raw sampling rate, shift in s to add,
    number of trigger glitches removed).
    If events.tsv equals STI101, the 34 ms delay is still missing and must be
    added; if events.tsv is 34 ms later, it is already corrected.
    A glitch is a trigger value that is replaced by the next value within
    2 samples (e.g. 0 -> 18 -> 19 when the code 19 is written; sub-02 run-04).
    events.tsv contains only the final value, so glitches are dropped here.
    """
    sfreq = raw.info["sfreq"]
    trig = mne.find_events(raw, stim_channel="STI101", mask=255,
                           shortest_event=1, verbose=False)
    glitch = np.r_[np.diff(trig[:, 0]) <= 2, False]
    trig = trig[~glitch]
    trig = trig[np.isin(trig[:, 2], list(C.CONDITIONS.values()))]
    if len(trig) != len(ev) or not np.array_equal(trig[:, 2], ev["value"].to_numpy()):
        raise RuntimeError(
            f"STI101 ({len(trig)} events) and events.tsv ({len(ev)}) do not match")
    tsv_samp = np.round(ev["onset"].to_numpy() * sfreq).astype(int)
    diff = tsv_samp - (trig[:, 0] - raw.first_samp)
    delay_samp = int(round(C.STIM_DELAY * sfreq))
    if np.all(np.abs(diff - delay_samp) <= 2):
        shift = 0.0              # already corrected in events.tsv
    elif np.all(np.abs(diff) <= 2):
        shift = C.STIM_DELAY     # not corrected yet
    else:
        raise RuntimeError(f"Unexpected STI101/events.tsv offsets: {np.unique(diff)}")
    return diff, shift, int(glitch.sum())


def label_repeats(ev):
    """Mark each initial presentation by how its image is repeated later [19].

    Adds columns `category` (FF/UF/SF), `presentation` (Ini/Imm/Del) and
    `repeat` ("imm", "del" or "none"; empty for repeats). Pairing uses
    `stim_file`, as stated in the preregistration [17].
    """
    ev = ev.copy()
    ev["presentation"] = ev["trial_type"].str[:3]
    ev["category"] = ev["trial_type"].str[3:]
    ev["repeat"] = ""
    reps = ev[ev["presentation"] != "Ini"]
    rep_of = dict(zip(reps["stim_file"], reps["presentation"].str.lower()))
    ini = ev["presentation"] == "Ini"
    ev.loc[ini, "repeat"] = ev.loc[ini, "stim_file"].map(rep_of).fillna("none")
    # sanity: every repeat has exactly one initial presentation of the same image
    n_ini = ev[ini].groupby("stim_file").size()
    assert (n_ini == 1).all(), "an image has more than one initial presentation"
    assert reps["stim_file"].isin(ev.loc[ini, "stim_file"]).all(), "repeat without initial"
    return ev


def condition_masks(md):
    """Boolean trial masks for every condition used in the analysis."""
    tt, rep = md["trial_type"], md["repeat"]
    masks = {name: (tt == name).to_numpy() for name in C.CONDITIONS}
    for cat in ("UF", "SF", "FF"):
        for r in ("imm", "del"):
            masks[f"Ini{cat}_{r}"] = ((tt == f"Ini{cat}") & (rep == r)).to_numpy()
    return masks


# --------------------------------------------------------------------------
# Cross-validated distance [18]
# --------------------------------------------------------------------------
def _fold_means(X, runs, k):
    test = runs == k
    train = ~test
    if not test.any() or not train.any():
        return None, None
    return X[train].mean(0), X[test].mean(0)


def cv_distance(Xa, ra, Xb, rb):
    """Leave-one-run-out cross-validated squared Euclidean distance.

    Xa, Xb : (n_trials, n_channels, n_times) single-trial data of A and B.
    ra, rb : run label of each trial.
    For each held-out run k: (mean_A_train - mean_B_train) . (mean_A_test -
    mean_B_test) / n_channels; the result is the mean over folds. Noise is
    independent between training and test runs, so the expected value is 0
    when A and B have the same true pattern (Walther et al., 2016).
    Returns (distance per time point, number of folds used).
    """
    n_ch = Xa.shape[1]
    vals = []
    for k in np.union1d(ra, rb):
        a_tr, a_te = _fold_means(Xa, ra, k)
        b_tr, b_te = _fold_means(Xb, rb, k)
        if a_tr is None or b_tr is None:
            continue            # a condition has no trial in the held-out run
        vals.append(((a_tr - b_tr) * (a_te - b_te)).sum(0) / n_ch)
    if not vals:
        raise ValueError("no fold with both conditions present")
    return np.mean(vals, 0), len(vals)


def cv_projection(X_from, r_from, X_to, r_to, X_dir0, r_dir0, X_dir1, r_dir1):
    """Exploratory [36.2]: projection of the change (to - from) onto the
    direction (dir1 - dir0), with the direction from training runs and the
    change from the held-out run. Units: V (length along the unit direction).
    """
    vals = []
    for k in np.union1d(r_from, r_to):
        f_tr, f_te = _fold_means(X_from, r_from, k)
        t_tr, t_te = _fold_means(X_to, r_to, k)
        d0_tr, _ = _fold_means(X_dir0, r_dir0, k)
        d1_tr, _ = _fold_means(X_dir1, r_dir1, k)
        if any(v is None for v in (f_tr, t_tr, d0_tr, d1_tr)):
            continue
        u = d1_tr - d0_tr
        u = u / np.linalg.norm(u, axis=0, keepdims=True)
        vals.append(((t_te - f_te) * u).sum(0))
    return np.mean(vals, 0), len(vals)
