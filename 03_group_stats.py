"""Group tests and figures [preregistration 32-36].

    python 03_group_stats.py

Uses every participant with a distances file and no exclusion flag.
Confirmatory sequence (100-600 ms): step 1 d(IniUF, IniFF) > 0, step 2 C1 (H1a),
step 3 C2 (H1b); each step is interpreted only if the one before succeeded.
Exploratory: E1 = dUF2 - dScr2, P1 (projection version of H1a), and all tests
on 600-800 ms.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from mne.stats import permutation_cluster_1samp_test

import config as C

CONFIRMATORY = [
    ("step1", "d_IniUF-IniFF", "d(IniUF, IniFF): famous vs unfamiliar"),
    ("H1a", "C1", "C1 = dUF1 - dScr1"),
    ("H1b", "C2", "C2 = (dUF1 - dScr1) - (dUF2 - dScr2)"),
]
EXPLORATORY = [
    ("delayed", "E1", "dUF2 - dScr2"),
    ("projection", "P1", "projection: ImmUF - ImmSF change toward IniFF"),
]


def load():
    subs, data, excluded = [], {}, {}
    for sub in C.SUBJECTS:
        d = C.DERIV_ROOT / f"sub-{sub}"
        f = d / f"sub-{sub}_distances.npz"
        if not f.exists():
            continue
        with open(d / f"sub-{sub}_preproc-log.json") as fh:
            log = json.load(fh)
        if log["exclude"]:
            excluded[sub] = log["exclude_reason"]
            continue
        z = np.load(f)
        subs.append(sub)
        for k in z.files:
            data.setdefault(k, []).append(z[k])
    times = data.pop("times")[0]
    return subs, excluded, times, {k: np.array(v) for k, v in data.items()}


def cluster_test(x, times, window):
    """x: (n_subjects, n_times). Two-sided cluster sign-flip test."""
    m = (times >= window[0] - 1e-9) & (times <= window[1] + 1e-9)
    xw, tw = x[:, m], times[m]
    n = len(xw)
    t_thr = stats.t.ppf(1 - C.ALPHA / 2, n - 1)        # 2.131 for n = 16
    t_obs, clusters, p_vals, _ = permutation_cluster_1samp_test(
        xw, threshold=t_thr, n_permutations=C.N_PERMUTATIONS, tail=0,
        out_type="mask", seed=C.STATS_SEED, verbose=False)
    out = []
    for c, p in zip(clusters, p_vals):
        idx = np.where(c)[0]
        per_sub = xw[:, idx].mean(1)
        out.append({
            "start_ms": round(tw[idx[0]] * 1000), "end_ms": round(tw[idx[-1]] * 1000),
            "sign": "positive" if t_obs[idx].sum() > 0 else "negative",
            "sum_t": float(t_obs[idx].sum()), "p": float(p),
            "mean": float(per_sub.mean()), "sd": float(per_sub.std(ddof=1)),
        })
    return {"n": n, "t_threshold": float(t_thr), "window_ms": [w * 1000 for w in window],
            "clusters": out, "t_obs": t_obs.tolist()}


def supported(res):
    return any(c["sign"] == "positive" and c["p"] < C.ALPHA for c in res["clusters"])


def main():
    subs, excluded, times, data = load()
    print(f"participants: {subs}; excluded: {excluded or 'none'}")
    outdir = C.DERIV_ROOT / "group"
    outdir.mkdir(parents=True, exist_ok=True)
    results = {"subjects": subs, "excluded": excluded}

    if len(subs) >= 3:
        go = True
        for name, key, label in CONFIRMATORY:
            r = cluster_test(data[key], times, C.WINDOW)
            r["label"] = label
            r["interpretable"] = go
            r["supported"] = supported(r)
            results[name] = r
            go = go and r["supported"]
        for name, key, label in EXPLORATORY:
            results[f"explore_{name}"] = cluster_test(data[key], times, C.WINDOW)
        for name, key, label in CONFIRMATORY:
            results[f"explore_{name}_600-800"] = cluster_test(
                data[key], times, C.EXPLORE_WINDOW)
        for k, r in results.items():
            if isinstance(r, dict) and "clusters" in r:
                sig = [c for c in r["clusters"] if c["p"] < C.ALPHA]
                print(f"{k:28s} n={r['n']}  significant clusters: "
                      + ("; ".join(f"{c['sign']} {c['start_ms']}-{c['end_ms']} ms "
                                   f"p={c['p']:.4f}" for c in sig) or "none"))
    else:
        print("fewer than 3 participants: figures only, no tests")

    with open(outdir / "group_results.json", "w") as f:
        json.dump(results, f, indent=2)
    plot(times, data, results, outdir / "group_timecourses.png", len(subs))


def plot(times, data, results, path, n):
    panels = [("d_IniUF-IniFF", "step1", "Step 1: d(IniUF, IniFF)"),
              (("dUF1", "dScr1"), None, "Shift toward IniFF after immediate repetition"),
              ("C1", "H1a", "H1a: C1 = ΔUF1 − ΔScr1"),
              ("C2", "H1b", "H1b: C2")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.5, 9), sharex=True)
    ms = times * 1000
    for ax, (keys, res_key, title) in zip(axes, panels):
        for k in (keys if isinstance(keys, tuple) else (keys,)):
            x = data[k]
            m = x.mean(0)
            se = x.std(0, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.zeros_like(m)
            ax.plot(ms, m, lw=1.5, label=k)
            ax.fill_between(ms, m - se, m + se, alpha=0.25, lw=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.axvline(0, color="k", lw=0.6)
        ax.axvspan(C.WINDOW[0] * 1000, C.WINDOW[1] * 1000, color="0.92", zorder=0)
        if res_key in results:
            for c in results[res_key]["clusters"]:
                if c["p"] < C.ALPHA:
                    ax.axvspan(c["start_ms"], c["end_ms"], color="tab:red", alpha=0.15)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel("µV²")
        if isinstance(keys, tuple):
            ax.legend(frameon=False, fontsize=8)
    axes[-1].set_xlabel("Time from stimulus onset (ms)")
    fig.suptitle(f"Cross-validated distances, mean ± SEM, n = {n}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
