"""Prediction intervals: static split-conformal and a delay-aware adaptive version."""
import numpy as np


def cqr_score(y, lo, hi):
    """How far the truth falls outside a raw quantile band (negative if inside)."""
    return np.maximum(lo - y, y - hi)


def conformal_quantile(s, alpha):
    s = np.asarray(s)
    return np.quantile(s, min(1.0, (1 - alpha) * (1 + 1 / len(s))), method="higher")


def static_offsets(scores, regime, alpha, n_regimes=6):
    """One offset per AQI regime (Mondrian CQR)."""
    return np.array([conformal_quantile(scores[regime == r], alpha)
                     if (regime == r).sum() >= 50 else conformal_quantile(scores, alpha)
                     for r in range(n_regimes)])


def adaptive_offsets(scores, regime, hour, h, offsets, alpha, lr=2.0, mask=None):
    """Update each regime's offset online, using only outcomes already observed.

    `hour` is the integer origin hour. A forecast made at time s for s+h is scored at
    s+h, so its error can first affect forecasts issued at s+h, not before. The update
    is quantile (pinball) tracking on the hourly mean miss rate:
        q_r <- q_r + lr * (miss_rate - alpha)
    Rows where `mask` is False receive an offset but give no feedback.
    Returns the offset each row used.
    """
    q = np.array(offsets, float)
    used = np.empty(len(scores))
    order = np.argsort(hour, kind="stable")
    t_sorted = hour[order]
    times, starts = np.unique(t_sorted, return_index=True)
    ends = np.append(starts[1:], len(order))
    done = 0
    for t, a, b in zip(times, starts, ends):
        while done < len(times) and times[done] + h <= t:
            i = order[starts[done]:ends[done]]
            i = i if mask is None else i[mask[i]]
            miss = scores[i] > used[i]
            for r in np.unique(regime[i]):
                q[r] += lr * (miss[regime[i] == r].mean() - alpha)
            done += 1
        i = order[a:b]
        used[i] = q[regime[i]]
    return used


def hour_index(ts):
    """Timestamps -> whole hours since the epoch, whatever their stored resolution."""
    return np.asarray(ts).astype("datetime64[h]").astype("int64")
