"""Combining experts: one global weight (the original method) vs a regime gate."""
import itertools

import numpy as np

from .config import SEED
from .features import bucketize


def global_weights(P, y, step=0.05):
    """Best single convex weight vector on the gate blocks, by grid search on MAE."""
    n = round(1 / step)
    best = (np.inf, None)
    for c in itertools.product(range(n + 1), repeat=P.shape[1] - 1):
        if sum(c) <= n:
            w = np.array([*c, n - sum(c)]) / n
            best = min(best, (float(np.abs(P @ w - y).mean()), tuple(w)))
    return np.array(best[1])


class RegimeGate:
    """Softmax gate giving every forecast its own convex mix of experts.

    Inputs describe the current pollution regime: AQI category, short-term trend,
    volatility, gap to neighbouring stations, how far the experts disagree, and the
    target hour. Month is left out on purpose: the gate is fitted on Jan-Jun only and
    would have to extrapolate it. Output is always inside the experts' range.
    """

    def __init__(self, seed=SEED):
        self.seed = seed

    @staticmethod
    def raw(X, P):
        aqi = X["aqi"].to_numpy()
        z = np.column_stack([
            X[["aqi_trend6", "aqi_trend24", "nb_gap"]].fillna(0).to_numpy() / 50,
            np.log1p(X[["aqi_std6", "aqi_std24"]].fillna(0).to_numpy()),
            (P - aqi[:, None]) / 50, P.std(1) / 20,
            X[["hour_sin", "hour_cos"]].to_numpy()])
        return np.concatenate([np.eye(6)[bucketize(aqi)], np.clip(z, -8, 8)], 1).astype("float32")

    def fit(self, X, P, y):
        import keras
        from keras import layers as L
        keras.utils.set_random_seed(self.seed)
        Z = self.raw(X, P)
        a, b = L.Input((Z.shape[1],)), L.Input((P.shape[1],))
        h = L.Dense(24, activation="tanh", kernel_regularizer="l2")(a)
        w = L.Dense(P.shape[1], activation="softmax", name="weights")(h)
        self.net = keras.Model([a, b], [L.Dot(1)([w, b]), w])
        train = keras.Model([a, b], self.net.outputs[0])
        train.compile(keras.optimizers.Adam(3e-3), "mae")
        train.fit([Z, P.astype("float32")], y, batch_size=1024, epochs=15, verbose=0)
        return self

    def predict(self, X, P):
        p, w = self.net.predict([self.raw(X, P), P.astype("float32")], batch_size=16384, verbose=0)
        return p.ravel(), w
