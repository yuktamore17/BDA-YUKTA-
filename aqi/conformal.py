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


def published_offsets(scores, group, hour, h, calib, alpha, rate, method="aci", ki=1.0):
    """Published online rules on the same panel data, with the same feedback delay.

    `calib` holds one array of calibration scores per group.
    aci: Gibbs & Candes (2021). The error level a_g moves by rate * (alpha - miss), and the
         margin is the (1 - a_g) quantile of the calibration scores (their maximum if a_g <= 0).
    pi:  Angelopoulos et al. (2023), quantile tracking plus error integration. The step is
         rate * (99th percentile of |calibration scores|); the integrator is their tangent saturation
         function, weighted by `ki`. Their optional forecasting model for scores is left out.
    """
    n = len(calib)
    S = [np.sort(c) for c in calib]
    B = np.array([np.quantile(np.abs(c), .99) for c in S])
    q = np.array([conformal_quantile(c, alpha) for c in S])
    level, total, count = np.full(n, alpha), np.zeros(n), np.zeros(n)
    margin = q.copy()
    order = np.argsort(hour, kind="stable")
    times, starts = np.unique(hour[order], return_index=True)
    ends = np.append(starts[1:], len(order))
    # saturation constant suggested in the PID paper, for a tolerance of 0.1 after T steps
    c_sat = 2 / np.pi * (np.ceil(np.log(len(times)) * .1) - 1 / np.log(len(times)))
    used, done = np.empty(len(scores)), 0
    for t, a, b in zip(times, starts, ends):
        while done < len(times) and times[done] + h <= t:
            i = order[starts[done]:ends[done]]
            miss, g = scores[i] > used[i], group[i]
            for r in np.unique(g):
                e = miss[g == r].mean() - alpha
                if method == "aci":
                    level[r] -= rate * e
                    k = int(np.ceil((1 - level[r]) * (len(S[r]) + 1))) - 1
                    margin[r] = S[r][np.clip(k, 0, len(S[r]) - 1)]
                else:
                    total[r] += e
                    count[r] += 1
                    q[r] += rate * B[r] * e
                    z = np.clip(total[r] * np.log(count[r] + 1) / (c_sat * (count[r] + 1)), -1.5, 1.5)
                    margin[r] = q[r] + ki * B[r] * np.tan(z)
            done += 1
        i = order[a:b]
        used[i] = margin[group[i]]
    return used
