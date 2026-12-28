"""Delay-aware online learning on top of frozen forecasters.

The base models are never retrained. After deployment, three light quantities keep
adapting per group (AQI category or station), using only outcomes already observed:
  * expert weights   - discounted exponential weighting of absolute errors
  * a bias offset    - quantile tracking at level 0.5 (the median)
  * interval offsets - the same tracking rule at level 1 - alpha (aqi/conformal.py)
A forecast issued at s for s+h can influence others only from time s+h.
"""
import numpy as np


def online_combine(y, P, group, hour, h, eta=0.0, gamma=0.99, lr=0.0):
    """Return online predictions and the weights each row used.

    y: outcomes; P: (n, K) expert forecasts; group: integer labels; hour: origin hour.
    eta=0 and lr=0 reduce to the equal average of the experts.
    """
    y, P = np.asarray(y, float), np.asarray(P, float)
    K, G = P.shape[1], int(group.max()) + 1
    loss, bias = np.zeros((G, K)), np.zeros(G)
    err = np.abs(P - y[:, None])
    order = np.argsort(hour, kind="stable")
    times, starts = np.unique(hour[order], return_index=True)
    ends = np.append(starts[1:], len(order))
    out, used = np.empty(len(y)), np.empty((len(y), K))
    done = 0
    for t, a, b in zip(times, starts, ends):
        while done < len(times) and times[done] + h <= t:
            i = order[starts[done]:ends[done]]
            g = group[i]
            n = np.bincount(g, minlength=G)
            on = n > 0
            for k in range(K):
                loss[on, k] = gamma * loss[on, k] + np.bincount(g, err[i, k], G)[on] / n[on]
            bias[on] += lr * (np.bincount(g, y[i] > out[i], G)[on] / n[on] - 0.5)
            done += 1
        i = order[a:b]
        L = loss[group[i]]
        w = np.exp(-eta * (L - L.min(1, keepdims=True)))
        w /= w.sum(1, keepdims=True)
        used[i] = w
        out[i] = np.maximum(0, (w * P[i]).sum(1) + bias[group[i]])
    return out, used
