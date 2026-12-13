"""Simulation checks of the cross-validated distance (run: python tests/test_cv_distance.py).

1. Two conditions with the same true pattern: the mean distance is about 0,
   while the plain (not cross-validated) distance is clearly positive.
2. Two conditions that differ by a known vector: the distance recovers
   |difference|^2 / n_channels.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lib  # noqa: E402

rng = np.random.default_rng(0)
n_ch, n_t, n_runs, per_run, noise = 70, 5, 6, 12, 5.0


def simulate(mean):
    X = mean[None] + noise * rng.standard_normal((n_runs * per_run, n_ch, n_t))
    return X, np.repeat(np.arange(1, n_runs + 1), per_run)


base = rng.standard_normal((n_ch, n_t))
cv, plain = [], []
for _ in range(300):
    Xa, ra = simulate(base)
    Xb, rb = simulate(base)
    cv.append(lib.cv_distance(Xa, ra, Xb, rb)[0].mean())
    plain.append(((Xa.mean(0) - Xb.mean(0)) ** 2).sum(0).mean() / n_ch)
cv, plain = np.array(cv), np.array(plain)
print(f"same pattern: cv {cv.mean():+.4f} (SE {cv.std() / np.sqrt(len(cv)):.4f}), "
      f"plain {plain.mean():.4f}")
assert abs(cv.mean()) < 3 * cv.std() / np.sqrt(len(cv))
assert plain.mean() > 10 * cv.std() / np.sqrt(len(cv))

shift = rng.standard_normal((n_ch, n_t))
true = (shift ** 2).sum(0) / n_ch
est = np.mean([lib.cv_distance(*simulate(base + shift), *simulate(base))[0]
               for _ in range(300)], 0)
print("known difference: true", np.round(true, 3), "estimated", np.round(est, 3))
assert np.allclose(est, true, rtol=0.1)

# a held-out run without trials of one condition is skipped
Xa, ra = simulate(base)
Xb, rb = simulate(base)
keep = rb != 3
_, folds = lib.cv_distance(Xa, ra, Xb[keep], rb[keep])
assert folds == n_runs - 1
print("all checks passed")
