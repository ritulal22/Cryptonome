"""Anomaly detection ensemble: Isolation Forest + Autoencoder on log-scaled behavioural features.

* IsolationForest  : scikit-learn
* Autoencoder      : scikit-learn MLP (default, deterministic) or PyTorch (`ae_backend: torch`)
Raw model scores are converted to 0-1 anomaly scores through the empirical CDF of the training
scores, so a trained model can score *new* data (and earlier time windows) on the same scale.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler

from .config import Config
from .schema import FEATURE_BY_NAME, FEATURE_NAMES

CLIP = 10.0
MODEL_VERSION = 1
MIN_TRAINING_WALLETS = 20


class SklearnAE:
    name = "sklearn-mlp"

    def __init__(self, d: int, cfg: Config):
        h1, h2 = max(6, d // 2), max(3, d // 4)
        self.net = MLPRegressor(hidden_layer_sizes=(h1, h2, h1), activation="tanh", solver="adam",
                                alpha=1e-3, learning_rate_init=3e-3, max_iter=cfg.ae_epochs,
                                random_state=cfg.seed, early_stopping=False)

    def fit(self, X: np.ndarray):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.net.fit(X, X)
        return self

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        return self.net.predict(X)


class TorchAE:
    name = "torch"

    def __init__(self, d: int, cfg: Config):
        try:
            import torch  # noqa: F401
        except ImportError as e:
            raise RuntimeError("ae_backend='torch' needs `pip install torch` (or use 'sklearn').") from e
        self.d, self.epochs, self.seed = d, cfg.ae_epochs, cfg.seed
        self.state = None

    def _build(self):
        import torch.nn as nn
        h1, h2 = max(6, self.d // 2), max(3, self.d // 4)
        return nn.Sequential(nn.Linear(self.d, h1), nn.Tanh(), nn.Linear(h1, h2), nn.Tanh(),
                             nn.Linear(h2, h1), nn.Tanh(), nn.Linear(h1, self.d))

    def fit(self, X: np.ndarray):
        import torch
        torch.manual_seed(self.seed)
        m = self._build()
        opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
        xt = torch.tensor(X, dtype=torch.float32)
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = torch.mean((m(xt) - xt) ** 2)
            loss.backward()
            opt.step()
        self.state = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        return self

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        import torch
        m = self._build()
        m.load_state_dict(self.state)
        m.eval()
        with torch.no_grad():
            return m(torch.tensor(X, dtype=torch.float32)).numpy()


def _ecdf(ref_sorted: np.ndarray, x: np.ndarray) -> np.ndarray:
    lo = np.searchsorted(ref_sorted, x, side="left")
    hi = np.searchsorted(ref_sorted, x, side="right")
    return (lo + hi) / 2.0 / max(len(ref_sorted), 1)


class AnomalyEnsemble:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.features = list(FEATURE_NAMES)
        self.version = MODEL_VERSION
        self.fitted = False
        self.ae = None
        self.ae_backend = "none"

    # ------------------------------------------------------------------ preprocessing
    def _log(self, F: pd.DataFrame) -> np.ndarray:
        X = F[self.features].to_numpy(float).copy()
        for j, name in enumerate(self.features):
            if FEATURE_BY_NAME[name].log:
                X[:, j] = np.log1p(np.clip(X[:, j], 0, None))
        return X

    def transform(self, F: pd.DataFrame) -> np.ndarray:
        """Raw features -> log1p (heavy-tailed cols) -> robust scaling -> clipped."""
        return np.clip(self.scaler.transform(self._log(F)), -CLIP, CLIP)

    # ------------------------------------------------------------------ raw scores on scaled data
    def if_raw(self, Xs: np.ndarray) -> np.ndarray:
        return -self.iforest.score_samples(Xs)

    def ae_raw(self, Xs: np.ndarray) -> np.ndarray:
        return np.mean((Xs - self.ae.reconstruct(Xs)) ** 2, axis=1)

    # ------------------------------------------------------------------ fit / score
    def fit(self, F: pd.DataFrame) -> "AnomalyEnsemble":
        if len(F) < MIN_TRAINING_WALLETS:
            raise ValueError(f"Need at least {MIN_TRAINING_WALLETS} scorable wallets to train the models (got {len(F)}).")
        cfg = self.cfg
        X = self._log(F)
        self.scaler = RobustScaler(quantile_range=(25, 75)).fit(X)
        Xs = np.clip(self.scaler.transform(X), -CLIP, CLIP)
        self.iforest = IsolationForest(n_estimators=cfg.iforest_estimators, max_samples=min(256, len(Xs)),
                                       contamination="auto", random_state=cfg.seed).fit(Xs)
        raw_if = self.if_raw(Xs)
        self.ref_if = np.sort(raw_if)
        self.if_scale = float(raw_if.std()) or 1.0
        backend = cfg.ae_backend.lower()
        if backend == "none":
            self.ae, self.ae_backend = None, "none"
        else:
            ae = TorchAE(Xs.shape[1], cfg) if backend == "torch" else SklearnAE(Xs.shape[1], cfg)
            self.ae = ae.fit(Xs)
            self.ae_backend = ae.name
            raw_ae = self.ae_raw(Xs)
            self.ref_ae = np.sort(raw_ae)
            self.ae_scale = float(raw_ae.std()) or 1.0
        # reference distribution of raw features (for human-readable explanations)
        self.ref_features = {c: np.sort(F[c].to_numpy(float)) for c in self.features}
        self.ref_median = {c: float(np.median(F[c])) for c in self.features}
        self.fitted = True
        return self

    def weights(self) -> tuple[float, float]:
        if self.ae is None:
            return 1.0, 0.0
        w_if, w_ae = self.cfg.weight_iforest, self.cfg.weight_ae
        s = (w_if + w_ae) or 1.0
        return w_if / s, w_ae / s

    def score(self, F: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Model is not fitted.")
        Xs = self.transform(F)
        out = pd.DataFrame(index=F.index)
        r_if = self.if_raw(Xs)
        out["if_raw"] = r_if
        out["if_score"] = _ecdf(self.ref_if, r_if)
        w_if, w_ae = self.weights()
        if self.ae is not None:
            r_ae = self.ae_raw(Xs)
            out["ae_raw"] = r_ae
            out["ae_score"] = _ecdf(self.ref_ae, r_ae)
            out["anomaly"] = w_if * out["if_score"] + w_ae * out["ae_score"]
        else:
            out["ae_raw"] = np.nan
            out["ae_score"] = out["if_score"]
            out["anomaly"] = out["if_score"]
        return out

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        import joblib
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "AnomalyEnsemble":
        """SECURITY: model files are pickles - only load files you created yourself."""
        import joblib
        m = joblib.load(path)
        if not isinstance(m, AnomalyEnsemble) or m.version != MODEL_VERSION:
            raise ValueError("Not a compatible Cryptonome model file.")
        return m
