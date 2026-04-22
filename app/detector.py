import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from app.features import FeatureExtractor

MIN_TRAIN_IMAGES = 5


class AnomalyDetector:
    def __init__(self, threshold_multiplier: float = 2.5):
        self._extractor = FeatureExtractor()
        self._mean: np.ndarray | None = None
        self._cov_inv: np.ndarray | None = None
        self.threshold: float = 0.0
        self.is_fitted: bool = False
        self._threshold_multiplier = threshold_multiplier

    def fit(self, images: list[Image.Image]) -> None:
        if len(images) < MIN_TRAIN_IMAGES:
            raise ValueError(f"최소 {MIN_TRAIN_IMAGES}장 이상의 이미지가 필요합니다.")

        features = np.stack([self._extractor.extract(img) for img in images])
        self._mean = features.mean(axis=0)

        cov = np.cov(features.T)
        cov += np.eye(cov.shape[0]) * 1e-6  # 수치 안정성
        self._cov_inv = np.linalg.inv(cov)

        train_scores = [self._mahalanobis(f) for f in features]
        self.threshold = float(np.mean(train_scores) + self._threshold_multiplier * np.std(train_scores))
        self.is_fitted = True

    def score(self, image: Image.Image) -> float:
        if not self.is_fitted:
            raise RuntimeError("학습되지 않은 모델입니다. fit()을 먼저 호출하세요.")
        features = self._extractor.extract(image)
        return self._mahalanobis(features)

    def predict(self, image: Image.Image) -> bool:
        return self.score(image) > self.threshold

    def save(self, path: str | Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("학습되지 않은 모델은 저장할 수 없습니다.")
        state = {
            'mean': self._mean,
            'cov_inv': self._cov_inv,
            'threshold': self.threshold,
            'threshold_multiplier': self._threshold_multiplier,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path: str | Path) -> 'AnomalyDetector':
        with open(path, 'rb') as f:
            state = pickle.load(f)
        detector = cls(threshold_multiplier=state['threshold_multiplier'])
        detector._mean = state['mean']
        detector._cov_inv = state['cov_inv']
        detector.threshold = state['threshold']
        detector.is_fitted = True
        return detector

    def _mahalanobis(self, features: np.ndarray) -> float:
        diff = features - self._mean
        return float(np.sqrt(diff @ self._cov_inv @ diff))
