"""Cross-validated distances, shifts and contrasts per participant [18, 19, 36].

    python 02_distances.py 01 02 ...   |   python 02_distances.py all

Reads sub-XX-epo.fif from 01_preprocess.py and writes sub-XX_distances.npz with
the full epoch (-200..800 ms); the window is cut in 03_group_stats.py.
Distances are in uV^2, projections in uV.
"""

import json
import sys

import numpy as np

import mne

import config as C
import lib

mne.set_log_level("WARNING")

# pairs of conditions whose distance is needed
PAIRS = {
    "IniUF-IniFF": ("IniUF", "IniFF"),          # step 1 check
    "IniUF_imm-IniFF": ("IniUF_imm", "IniFF"),
    "ImmUF-IniFF": ("ImmUF", "IniFF"),
    "IniUF_del-IniFF": ("IniUF_del", "IniFF"),
    "DelUF-IniFF": ("DelUF", "IniFF"),
    "IniSF_imm-IniFF": ("IniSF_imm", "IniFF"),
    "ImmSF-IniFF": ("ImmSF", "IniFF"),
    "IniSF_del-IniFF": ("IniSF_del", "IniFF"),
    "DelSF-IniFF": ("DelSF", "IniFF"),
}


def distances(sub):
    out = C.deriv_dir(sub)
    epochs = mne.read_epochs(out / f"sub-{sub}-epo.fif", preload=True)
    X = epochs.get_data(picks="eeg") * 1e6          # V -> uV
    runs = epochs.metadata["run"].to_numpy()
    masks = lib.condition_masks(epochs.metadata)

    def sel(name):
        m = masks[name]
        return X[m], runs[m]

    d, folds = {}, {}
    for key, (a, b) in PAIRS.items():
        d[key], folds[key] = lib.cv_distance(*sel(a), *sel(b))

    res = {f"d_{k}": v for k, v in d.items()}
    # shifts [19]: positive = repeated stimuli are closer to IniFF
    res["dUF1"] = d["IniUF_imm-IniFF"] - d["ImmUF-IniFF"]
    res["dUF2"] = d["IniUF_del-IniFF"] - d["DelUF-IniFF"]
    res["dScr1"] = d["IniSF_imm-IniFF"] - d["ImmSF-IniFF"]
    res["dScr2"] = d["IniSF_del-IniFF"] - d["DelSF-IniFF"]
    res["C1"] = res["dUF1"] - res["dScr1"]                    # H1a
    res["C2"] = res["C1"] - (res["dUF2"] - res["dScr2"])      # H1b
    res["E1"] = res["dUF2"] - res["dScr2"]                    # exploratory 36.1

    # exploratory [36.2]: projection of the repetition change onto IniUF -> IniFF
    for cat, rep, rcond in (("UF", "imm", "ImmUF"), ("SF", "imm", "ImmSF"),
                            ("UF", "del", "DelUF"), ("SF", "del", "DelSF")):
        res[f"proj_{rcond}"], _ = lib.cv_projection(
            *sel(f"Ini{cat}_{rep}"), *sel(rcond), *sel("IniUF"), *sel("IniFF"))
    res["P1"] = res["proj_ImmUF"] - res["proj_ImmSF"]

    counts = {k: int(v.sum()) for k, v in masks.items()}
    np.savez(out / f"sub-{sub}_distances.npz", times=epochs.times, **res)
    with open(out / f"sub-{sub}_distances-info.json", "w") as f:
        json.dump({"trials": counts, "folds": folds,
                   "runs": sorted(int(r) for r in set(runs))}, f, indent=2)
    win = (epochs.times >= C.WINDOW[0]) & (epochs.times <= C.WINDOW[1])
    print(f"sub-{sub}: folds {set(folds.values())}; mean over 100-600 ms: "
          + ", ".join(f"{k} {res[k][win].mean():+.3f}"
                      for k in ("d_IniUF-IniFF", "dUF1", "dScr1", "C1", "C2")))


if __name__ == "__main__":
    args = sys.argv[1:] or ["01"]
    subs = C.SUBJECTS if args == ["all"] else [f"{int(a):02d}" for a in args]
    for s in subs:
        distances(s)
