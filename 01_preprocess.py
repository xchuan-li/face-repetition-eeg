"""Preprocessing and epoching of one or more participants [preregistration 23-30].

    python 01_preprocess.py 01            # one participant
    python 01_preprocess.py 01 02 03      # several
    python 01_preprocess.py all           # all 16

Steps per participant:
 1. read each run, keep EEG, EOG061/062, ECG063, STI101
 2. read events.tsv, compare with STI101, correct the 34 ms delay if needed
 3. band-pass 0.1-40 Hz, each run separately
 4. resample to 250 Hz
 5. bad channels per run (flat or SD > 3 x median); union over runs
 6. concatenate the runs (boundaries are annotated, epochs across them dropped)
 7. FastICA on a 1 Hz high-pass copy; remove components that follow EOG061/062
 8. interpolate bad channels (spherical splines)
 9. average reference
10. epochs -200..800 ms, baseline -200..0 ms, run and image kept as metadata
11. reject epochs with peak-to-peak > 150 uV
Outputs go to DERIV_ROOT/sub-XX (see config.py); a JSON file logs every decision.
"""

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mne

import config as C
import lib

mne.set_log_level("WARNING")


def load_run(sub, run, log):
    raw = mne.io.read_raw_fif(C.raw_path(sub, run), preload=False)
    raw.pick(["eeg", "eog", "ecg", "stim"])
    raw.pick([ch for ch in raw.ch_names
              if ch.startswith(("EEG", "EOG", "ECG")) or ch == "STI101"])
    raw.load_data()
    n_eeg = len(mne.pick_types(raw.info, eeg=True))
    assert n_eeg == 70, f"expected 70 EEG channels, found {n_eeg}"
    assert all(ch in raw.ch_names for ch in C.EOG_CHANNELS)

    ev = lib.read_events_tsv(sub, run)
    diff, shift, n_glitch = lib.check_stim_delay(raw, ev)
    ev["onset"] = ev["onset"] + shift
    log["runs"][run] = {
        "n_events": len(ev),
        "tsv_minus_sti101_samples": sorted(set(int(d) for d in diff)),
        "shift_added_s": shift,
        "sti101_glitches_removed": n_glitch,
        "sfreq_raw": raw.info["sfreq"],
    }

    # 3. filter (EEG and EOG; zero-phase FIR, MNE default design)
    raw.filter(C.L_FREQ, C.H_FREQ, picks=["eeg", "eog"], phase="zero",
               fir_design="firwin")
    # 4. resample; onsets stay in seconds from the first sample
    raw.resample(C.SFREQ)

    # 5. bad channels on the filtered continuous data of this run
    eeg = raw.get_data(picks="eeg")
    sd = eeg.std(axis=1)
    names = np.array(raw.copy().pick("eeg").ch_names)
    flat = names[sd < C.FLAT_SD]
    noisy = names[sd > C.SD_RATIO * np.median(sd)]
    log["runs"][run]["bad_flat"] = flat.tolist()
    log["runs"][run]["bad_noisy"] = noisy.tolist()
    return raw, ev, set(flat) | set(noisy)


def preprocess(sub):
    out = C.deriv_dir(sub)
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)
    log = {"subject": sub, "mne_version": mne.__version__, "runs": {}}

    runs = [r for r in C.RUNS if C.raw_path(sub, r).exists()]
    missing = sorted(set(C.RUNS) - set(runs))
    if missing:
        print(f"sub-{sub}: runs {missing} not found locally, continuing without them")
    log["runs_used"] = runs
    log["runs_missing"] = missing
    if len(runs) < 2:
        raise RuntimeError("leave-one-run-out needs at least two runs")

    raws, evs, bads = [], [], set()
    for run in runs:
        print(f"sub-{sub} run-{run}: read, filter, resample")
        raw, ev, bad = load_run(sub, run, log)
        raws.append(raw)
        evs.append(ev)
        bads |= bad

    # onsets in the concatenated recording
    offset = 0.0
    for raw, ev in zip(raws, evs):
        ev["onset"] = ev["onset"] + offset
        offset += raw.n_times / raw.info["sfreq"]
        raw.info["bads"] = sorted(bads)
    md = lib.label_repeats(pd.concat(evs, ignore_index=True))

    # 6. concatenate. Head position (dev_head_t) differs between runs; it only
    # places the MEG sensors relative to the head and does not touch EEG, so
    # the first run's value is copied to the others.
    for r in raws[1:]:
        r.info["dev_head_t"] = raws[0].info["dev_head_t"]
    raw = mne.concatenate_raws(raws)
    log["bad_channels"] = sorted(bads)

    # 7. ICA on a 1 Hz high-pass copy (filtering stops at run boundaries)
    raw_ica = raw.copy().filter(C.ICA_L_FREQ, None, picks=["eeg", "eog"])
    ica = mne.preprocessing.ICA(n_components=C.ICA_N_COMPONENTS, method=C.ICA_METHOD,
                                random_state=C.ICA_SEED, max_iter="auto")
    ica.fit(raw_ica, picks="eeg")       # bad channels are left out by default
    eog_idx, eog_scores = ica.find_bads_eog(raw_ica, ch_name=C.EOG_CHANNELS,
                                            threshold=C.EOG_Z)
    ica.exclude = sorted(eog_idx)
    log["ica"] = {
        "n_components": int(ica.n_components_),
        "excluded": [int(i) for i in ica.exclude],
        "max_abs_score_per_eog": {
            ch: float(np.max(np.abs(s))) for ch, s in zip(C.EOG_CHANNELS, eog_scores)},
    }
    ica.save(out / f"sub-{sub}_ica.fif", overwrite=True)
    if ica.exclude:
        figs = ica.plot_components(picks=ica.exclude, show=False)
        for i, f in enumerate(figs if isinstance(figs, list) else [figs]):
            f.savefig(figdir / f"ica_excluded_components_{i}.png", dpi=150)
        eog_evoked = mne.preprocessing.create_eog_epochs(
            raw_ica, ch_name="EOG062", baseline=(-0.5, -0.2)).average()
        f = ica.plot_overlay(eog_evoked, exclude=ica.exclude, picks="eeg", show=False)
        f.savefig(figdir / "ica_blink_before_after.png", dpi=150)
    plt.close("all")
    del raw_ica

    ica.apply(raw)                      # remove eye components from the 0.1-40 Hz data
    # 8. interpolate, 9. average reference
    raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average", projection=False)
    raw.save(out / f"sub-{sub}_proc-clean_raw.fif", overwrite=True)

    # 10. epochs
    samples = raw.first_samp + np.round(md["onset"].to_numpy() * raw.info["sfreq"]).astype(int)
    events = np.column_stack([samples, np.zeros(len(md), int), md["value"].to_numpy()])
    epochs = mne.Epochs(raw, events, event_id=C.CONDITIONS, tmin=C.TMIN, tmax=C.TMAX,
                        baseline=C.BASELINE, picks="eeg", metadata=md,
                        reject=None, reject_by_annotation=True, preload=True)
    n_boundary = len(md) - len(epochs)
    # 11. peak-to-peak rejection over the whole epoch
    epochs.drop_bad(reject=dict(eeg=C.REJECT_PTP))
    epochs.save(out / f"sub-{sub}-epo.fif", overwrite=True)

    counts_before = lib.condition_masks(md)
    counts_after = lib.condition_masks(epochs.metadata)
    log["epochs"] = {
        "n_events": len(md),
        "dropped_at_run_boundary": int(n_boundary),
        "n_kept": len(epochs),
        "rejected_fraction": round(1 - len(epochs) / len(md), 4),
        "trials_before": {k: int(v.sum()) for k, v in counts_before.items()},
        "trials_after": {k: int(v.sum()) for k, v in counts_after.items()},
    }
    low = [k for k in C.EXCLUSION_CONDITIONS if counts_after[k].sum() < C.MIN_TRIALS]
    log["exclude"] = bool(low)
    log["exclude_reason"] = low

    fig = epochs.plot_drop_log(show=False)
    fig.savefig(figdir / "drop_log.png", dpi=150)
    plot_erps(epochs, figdir)
    plt.close("all")

    with open(out / f"sub-{sub}_preproc-log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps({k: log[k] for k in ("bad_channels", "ica", "exclude")}, indent=2))
    return log


def plot_erps(epochs, figdir):
    """Figures for checking the data (not part of the confirmatory analysis)."""
    evokeds = {name: epochs[name].average() for name in ("IniFF", "IniUF", "IniSF")}
    # right occipito-temporal ROI used for the N170 in the course (session 06)
    roi = ["EEG060", "EEG065", "EEG070"]
    figs = mne.viz.plot_compare_evokeds(evokeds, picks=roi, combine="mean",
                                        title="Initial presentations, right OT ROI",
                                        show=False)
    figs[0].savefig(figdir / "erp_initial_right_ot.png", dpi=150)
    figs = mne.viz.plot_compare_evokeds(evokeds, picks="eeg", combine="gfp",
                                        title="Initial presentations, GFP", show=False)
    figs[0].savefig(figdir / "erp_initial_gfp.png", dpi=150)
    fig = evokeds["IniUF"].plot_joint(times=[0.1, 0.17, 0.25, 0.4], show=False,
                                      title="Unfamiliar faces, initial")
    fig.savefig(figdir / "erp_iniuf_joint.png", dpi=150)


if __name__ == "__main__":
    args = sys.argv[1:] or ["01"]
    subs = C.SUBJECTS if args == ["all"] else [f"{int(a):02d}" for a in args]
    for s in subs:
        preprocess(s)
