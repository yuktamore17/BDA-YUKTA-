"""Base forecasters. All predict the *change* from the current AQI by default."""
import os
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import SEED
from .features import bucketize

# eval_set works in every LightGBM 4.x; newer versions warn about it
warnings.filterwarnings("ignore", message=".*eval_set.*")

LGB_PARAMS = dict(learning_rate=0.08, num_leaves=95, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                  reg_lambda=1.0, n_jobs=int(os.environ.get("OMP_NUM_THREADS", -1)), verbosity=-1, random_state=SEED)


def fit_lgb(X, y, Xv, yv, objective="l1", rounds=800, **kw):
    m = lgb.LGBMRegressor(objective=objective, n_estimators=rounds, **{**LGB_PARAMS, **kw})
    m.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


class WideDeep:
    """Wide & Deep network on past-only inputs.

    Wide: one-hot current AQI category x state, and target hour. Deep: robust-scaled
    numeric features plus missingness flags, so incomplete rows are kept.
    """

    def __init__(self, seed=SEED, epochs=25):
        self.seed, self.epochs = seed, epochs

    def _wide(self, X, state, hour):
        s = pd.Categorical(state, categories=self.states).codes + 1     # 0 = unseen
        cross = s * 6 + bucketize(X["aqi"].to_numpy())
        return cross.astype("int32"), np.asarray(hour, "int32")

    def _deep(self, X):
        A = X.to_numpy("float32")
        miss = np.isnan(A)
        Z = np.clip((A - self.med) / self.iqr, -8, 8)
        return np.concatenate([np.where(miss, 0, Z), miss[:, self.has_nan]], 1).astype("float32")

    def fit(self, X, state, hour, y, Xv, sv, hv, yv):
        import keras
        from keras import layers as L
        keras.utils.set_random_seed(self.seed)
        self.states = sorted(pd.unique(state))
        A = X.to_numpy("float32")
        q1, self.med, q3 = np.nanpercentile(A[::7], [25, 50, 75], axis=0)
        self.iqr = np.where(q3 - q1 > 1e-6, q3 - q1, 1.0)
        self.has_nan = np.isnan(A).any(0)
        self.scale = float(np.mean(np.abs(y))) + 1e-6
        D = self._deep(X)
        ic, ih = L.Input((), dtype="int32"), L.Input((), dtype="int32")
        idp = L.Input((D.shape[1],))
        z = idp
        for units in (128, 64):
            z = L.Dropout(0.1)(L.LayerNormalization()(L.Dense(units, activation="relu")(z)))
        n = 6 * (len(self.states) + 1)
        out = L.Add()([L.Dense(1)(z), L.Embedding(n, 1, embeddings_initializer="zeros")(ic),
                       L.Embedding(24, 1, embeddings_initializer="zeros")(ih)])
        self.net = keras.Model([ic, ih, idp], out)
        self.net.compile(keras.optimizers.Adam(1e-3), "mae")
        self.net.fit([*self._wide(X, state, hour), D], y / self.scale, batch_size=2048,
                     epochs=self.epochs, verbose=0,
                     validation_data=([*self._wide(Xv, sv, hv), self._deep(Xv)], yv / self.scale),
                     callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
                                keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.4)])
        return self

    def predict(self, X, state, hour):
        p = self.net.predict([*self._wide(X, state, hour), self._deep(X)], batch_size=16384, verbose=0)
        return p.ravel() * self.scale
